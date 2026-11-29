from data_analyst_agent.config import PROJECT_ROOT
from data_analyst_agent.evaluation import load_questions, oracle_llm, results_match, run_eval
from data_analyst_agent.graph import AnalystAgent
from data_analyst_agent.warehouse import Warehouse

GOLD = {"columns": ["region", "revenue"], "rows": [["West", 100.0], ["East", 50.0]]}


def test_match_ignores_column_order_names_and_extra_columns():
    agent = {"columns": ["rev", "share", "name"], "rows": [[50.2, 0.33, "east"], [100.4, 0.67, "West"]]}
    assert results_match(GOLD, agent)


def test_match_respects_order_when_required():
    agent = {"columns": ["region", "revenue"], "rows": [["East", 50.0], ["West", 100.0]]}
    assert results_match(GOLD, agent, ordered=False)
    assert not results_match(GOLD, agent, ordered=True)


def test_match_rejects_wrong_numbers_and_row_counts():
    assert not results_match(GOLD, {"columns": ["r", "v"], "rows": [["West", 120.0], ["East", 50.0]]})
    assert not results_match(GOLD, {"columns": ["r", "v"], "rows": [["West", 100.0]]})
    assert not results_match(GOLD, None)


def test_match_rejects_wrong_pairing():
    agent = {"columns": ["region", "revenue"], "rows": [["West", 50.0], ["East", 100.0]]}
    assert not results_match(GOLD, agent)


def test_single_row_gold_accepts_sorted_longer_table():
    gold = {"columns": ["region", "growth"], "rows": [["West", 0.25]]}
    agent = {"columns": ["region", "growth"], "rows": [["West", 0.25], ["Midwest", 8.1]]}
    assert results_match(gold, agent)


def test_dates_and_timestamps_compare_equal():
    gold = {"columns": ["month"], "rows": [["2025-01-01T00:00:00"]]}
    assert results_match(gold, {"columns": ["m"], "rows": [["2025-01-01"]]})


def test_questions_file_is_valid():
    questions = load_questions(PROJECT_ROOT / "evals" / "questions.yaml")
    assert len(questions) >= 40
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["difficulty"] for q in questions} == {"easy", "medium", "hard"}


def test_oracle_run_scores_perfectly(settings, client, small_warehouse):
    questions = load_questions(PROJECT_ROOT / "evals" / "questions.yaml")
    gold_wh = Warehouse(str(small_warehouse))
    agent = AnalystAgent(oracle_llm(questions), client, settings)
    result = run_eval(agent, questions, lambda sql: gold_wh.run_query(sql, 5000), settings, "oracle")
    assert result["summary"]["accuracy"] == 1.0, [r for r in result["records"] if not r["correct"]]
