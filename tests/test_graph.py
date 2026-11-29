from pathlib import Path

from data_analyst_agent.graph import AnalystAgent
from data_analyst_agent.llm import ScriptedLLM
from data_analyst_agent.tools import MCPWarehouseClient

GOOD_SQL = "SELECT region, count(*) AS customers FROM customers GROUP BY region ORDER BY region"
ONE_STEP = {"reasoning": "Count customers by region.", "steps": [{"goal": "Customers per region"}],
            "needs_analysis": False, "chart_idea": None}
APPROVE = {"approved": True, "issues": []}


def script(**overrides):
    base = {
        "plan": [ONE_STEP],
        "write_sql": [{"sql": GOOD_SQL, "explanation": "counts"}],
        "critic": [APPROVE],
        "report": ["The West has the most customers."],
    }
    base.update(overrides)
    return ScriptedLLM(base)


def nodes(run):
    return [t["node"] for t in run.state["trace"]]


def test_happy_path(settings, client):
    agent = AnalystAgent(script(), client, settings)
    run = agent.ask("How many customers are in each region?")
    assert run.state["status"] == "done"
    assert run.answer_table["row_count"] == 5
    assert nodes(run) == ["start", "plan", "write_sql", "approve", "run_sql", "critic", "report"]
    assert run.state["report"].startswith("The West")
    assert run.usage["calls"] == 4


def test_self_corrects_bad_sql(settings, client):
    llm = script(write_sql=[{"sql": "SELECT regionn FROM customers", "explanation": "typo"},
                            {"sql": GOOD_SQL, "explanation": "fixed"}])
    run = AnalystAgent(llm, client, settings).ask("Customers by region?")
    assert run.state["status"] == "done"
    assert nodes(run).count("write_sql") == 2
    assert "failed" in llm.prompts["write_sql"][1] and "regionn" in llm.prompts["write_sql"][1]


def test_unsafe_sql_is_refused_then_fixed(settings, client):
    llm = script(write_sql=[{"sql": "DROP TABLE customers", "explanation": "bad"},
                            {"sql": GOOD_SQL, "explanation": "fixed"}])
    run = AnalystAgent(llm, client, settings).ask("Customers by region?")
    assert run.state["status"] == "done"
    assert "Only SELECT queries are allowed" in llm.prompts["write_sql"][1]


def test_gives_up_after_max_attempts(settings, client):
    llm = script(write_sql=[{"sql": "SELECT nope FROM customers", "explanation": "bad"}])
    run = AnalystAgent(llm, client, settings).ask("Customers by region?")
    assert run.state["status"] == "failed"
    assert nodes(run).count("write_sql") == settings.agent.max_sql_attempts


def test_human_approval_approve_and_reject(settings, client):
    settings.agent.approval_row_threshold = 10
    agent = AnalystAgent(script(), client, settings)
    run = agent.ask("Customers by region?", thread_id="t-approve")
    assert run.pending_approval and run.pending_approval["tables"] == ["customers"]
    assert run.state.get("results") == []
    run = agent.resume("t-approve", "approve")
    assert run.pending_approval is None and run.state["status"] == "done"

    run = agent.ask("Customers by region?", thread_id="t-reject")
    run = agent.resume("t-reject", "reject")
    assert run.state["status"] == "rejected" and not run.state["results"]
    assert "not approved" in run.state["report"]


def test_auto_approve_skips_interrupt(settings, client):
    settings.agent.approval_row_threshold = 10
    run = AnalystAgent(script(), client, settings).ask("Customers by region?", auto_approve=True)
    assert run.pending_approval is None and run.state["status"] == "done"


def test_critic_sends_work_back_once(settings, client):
    llm = script(critic=[{"approved": False, "issues": ["Sort by customer count, not region."]}, APPROVE])
    run = AnalystAgent(llm, client, settings).ask("Customers by region?")
    assert run.state["revisions"] == 1 and run.state["status"] == "done"
    assert nodes(run).count("plan") == 2
    assert "Sort by customer count" in llm.prompts["plan"][1]


def test_critic_rejection_after_max_revisions_adds_note(settings, client):
    llm = script(critic=[{"approved": False, "issues": ["Wrong period."]}])
    run = AnalystAgent(llm, client, settings).ask("Customers by region?")
    assert run.state["status"] == "done" and "Reviewer note" in run.state["report"]


def test_multi_step_plan_and_analysis(settings, client):
    plan = {"reasoning": "Revenue by year, then by category.",
            "steps": [{"goal": "Revenue by year"}, {"goal": "Revenue by category"}],
            "needs_analysis": True, "chart_idea": "bar chart of revenue by category"}
    llm = script(
        plan=[plan],
        write_sql=[
            {"sql": "SELECT year(order_date) AS yr, count(*) AS n FROM orders GROUP BY 1 ORDER BY 1", "explanation": ""},
            {"sql": "SELECT category, count(*) AS n FROM products GROUP BY 1 ORDER BY 1", "explanation": ""},
        ],
        analyze=[{"code": "print(df1['n'].sum())\nfig, ax = plt.subplots()\nax.bar(df['category'], df['n'])\nsave_chart(fig)"}],
    )
    run = AnalystAgent(llm, client, settings).ask("How does revenue break down?")
    assert len(run.state["results"]) == 2
    assert "Results of earlier steps" in llm.prompts["write_sql"][1]
    analysis = run.state["analysis"]
    assert analysis["error"] is None and analysis["stdout"].strip() == "120"
    assert Path(analysis["chart_path"]).exists()


def test_memory_across_turns(settings, client):
    llm = script(report=["First answer.", "Second answer."])
    agent = AnalystAgent(llm, client, settings)
    agent.ask("How many customers are in each region?", thread_id="conv")
    run = agent.ask("And which one is largest?", thread_id="conv")
    assert len(run.state["history"]) == 2
    assert "Earlier in this conversation" in llm.prompts["plan"][1]
    assert "How many customers are in each region?" in llm.prompts["plan"][1]


def test_end_to_end_over_mcp_stdio(settings, small_warehouse):
    """Full loop through the real MCP server, including self-correction from its error text."""
    mcp_client = MCPWarehouseClient(str(small_warehouse))
    llm = script(write_sql=[{"sql": "SELECT regionn FROM customers", "explanation": "typo"},
                            {"sql": GOOD_SQL, "explanation": "fixed"}])
    try:
        run = AnalystAgent(llm, mcp_client, settings).ask("Customers by region?")
        assert run.state["status"] == "done" and run.answer_table["row_count"] == 5
        assert "regionn" in llm.prompts["write_sql"][1] and "Error" in llm.prompts["write_sql"][1]
    finally:
        mcp_client.close()
