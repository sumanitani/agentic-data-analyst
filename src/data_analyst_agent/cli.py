"""Command line interface.

    analyst build-warehouse            # create data/warehouse.duckdb
    analyst ask "Which region grew slowest in Q3 2025, and why?"
    analyst chat                       # multi-turn conversation with approvals
    analyst eval                       # score the agent on evals/questions.yaml
    analyst eval --oracle              # check the harness itself (no API key needed)
"""

from __future__ import annotations

import argparse
import sys
import uuid

from .config import PROJECT_ROOT, load_settings
from .graph import RunResult
from .sandbox import preview


def _print_result(run: RunResult) -> None:
    state = run.state
    for i, res in enumerate(state.get("results") or [], start=1):
        print(f"\n--- Step {i}: {res['goal']}\n{res['sql']}\n\n{preview(res, 12)}")
    analysis = state.get("analysis") or {}
    if analysis.get("stdout"):
        print(f"\n--- Analysis output\n{analysis['stdout'].strip()}")
    if analysis.get("chart_path"):
        print(f"\nChart saved to {analysis['chart_path']}")
    critique = state.get("critique") or {}
    if critique:
        print(f"\n--- Critic: {'approved' if critique.get('approved') else 'issues: ' + '; '.join(critique.get('issues', []))}")
    print(f"\n=== Answer ({state.get('status')})\n{state.get('report', '')}")
    print(f"\n[{run.seconds}s, {run.usage.get('calls', 0)} LLM calls, "
          f"{run.usage.get('input_tokens', 0):,} in / {run.usage.get('output_tokens', 0):,} out tokens]")


def _handle_approvals(agent, run: RunResult) -> RunResult:
    while run.pending_approval:
        info = run.pending_approval
        print(f"\nApproval needed: this query scans about {info['estimated_rows_scanned']:,} rows "
              f"(limit {info['threshold']:,}) on {', '.join(info['tables'])}.\n{info['sql']}")
        answer = input("Run it? [y/N] ").strip().lower()
        run = agent.resume(run.thread_id, "approve" if answer in {"y", "yes"} else "reject")
    return run


def cmd_build(args, settings) -> None:
    from .warehouse import build_warehouse

    path = settings.resolve(settings.warehouse.path)
    counts = build_warehouse(path, settings.warehouse)
    print(f"Built {path}")
    for table, n in counts.items():
        print(f"  {table:<16} {n:>9,} rows")


def cmd_ask(args, settings) -> None:
    from .factory import make_agent

    agent = make_agent(settings, persistent=True)
    try:
        run = agent.ask(args.question, thread_id=args.thread, auto_approve=args.auto_approve)
        run = _handle_approvals(agent, run)
        _print_result(run)
        print(f"\nThread id: {run.thread_id} (pass --thread to ask a follow-up)")
    finally:
        agent.client.close()


def cmd_chat(args, settings) -> None:
    from .factory import make_agent

    agent = make_agent(settings, persistent=True)
    thread = args.thread or uuid.uuid4().hex[:12]
    print(f"Chatting on thread {thread}. Ask a business question, or 'quit' to stop.")
    try:
        while True:
            question = input("\nYou: ").strip()
            if question.lower() in {"quit", "exit", "q"}:
                break
            if question:
                _print_result(_handle_approvals(agent, agent.ask(question, thread_id=thread)))
    finally:
        agent.client.close()


def cmd_eval(args, settings) -> None:
    from .evaluation import load_questions, oracle_llm, run_eval, write_reports
    from .factory import make_agent, make_client
    from .warehouse import Warehouse

    questions = load_questions(PROJECT_ROOT / "evals" / "questions.yaml")
    if args.difficulty:
        questions = [q for q in questions if q["difficulty"] == args.difficulty]
    if args.limit:
        questions = questions[: args.limit]
    gold_wh = Warehouse(str(settings.resolve(settings.warehouse.path)))
    llm = oracle_llm(questions) if args.oracle else None
    client = make_client(settings, transport=args.transport)
    agent = make_agent(settings, llm=llm, client=client)
    label = "oracle" if args.oracle else settings.llm.model.replace("/", "_")
    print(f"Evaluating {len(questions)} questions with {label} ...")
    try:
        result = run_eval(agent, questions, lambda sql: gold_wh.run_query(sql, 5000), settings, label)
    finally:
        client.close()
    json_path, md_path = write_reports(result, settings.resolve(settings.reports_dir))
    s = result["summary"]
    print(f"\nAccuracy {s['accuracy']:.1%} (95% CI {s['accuracy_95ci'][0]:.1%}-{s['accuracy_95ci'][1]:.1%})")
    print(f"Reports: {md_path} and {json_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="analyst", description="Agentic AI data analyst")
    parser.add_argument("--config", help="Path to a YAML config (default: configs/config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build-warehouse", help="Generate the synthetic warehouse")

    p_ask = sub.add_parser("ask", help="Ask one question")
    p_ask.add_argument("question")
    p_ask.add_argument("--thread", help="Conversation id for follow-up questions")
    p_ask.add_argument("--auto-approve", action="store_true", help="Skip the human approval step")

    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat")
    p_chat.add_argument("--thread")

    p_eval = sub.add_parser("eval", help="Run the evaluation set")
    p_eval.add_argument("--oracle", action="store_true", help="Use gold SQL instead of a model (harness check)")
    p_eval.add_argument("--limit", type=int)
    p_eval.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p_eval.add_argument("--transport", choices=["stdio", "local"], help="Override mcp.transport")

    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    commands = {"build-warehouse": cmd_build, "ask": cmd_ask, "chat": cmd_chat, "eval": cmd_eval}
    try:
        commands[args.command](args, settings)
    except FileNotFoundError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
