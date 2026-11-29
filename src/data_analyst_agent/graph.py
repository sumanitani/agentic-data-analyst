"""The LangGraph workflow: plan -> write SQL -> approve -> run SQL (self-correcting loop)
-> optional Python analysis -> critic (can send work back) -> report.

State is checkpointed per conversation thread, which gives the agent memory of earlier
questions and lets it pause for human approval and resume later.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import prompts
from .config import Settings
from .llm import LLMClient
from .sandbox import frames_from_results, preview, run_analysis
from .schemas import AnalysisCode, CriticVerdict, Plan, SQLDraft
from .tools import ToolError, WarehouseClient, schema_text


class AnalystState(TypedDict, total=False):
    question: str
    auto_approve: bool
    history: list[dict[str, str]]
    plan: dict[str, Any] | None
    step_index: int
    sql: str
    sql_attempts: int
    errors: list[str]
    results: list[dict[str, Any]]
    analysis: dict[str, Any] | None
    critique: dict[str, Any] | None
    revisions: int
    report: str
    status: str
    trace: list[dict[str, Any]]


APPROVE_WORDS = {"approve", "approved", "yes", "y", "ok", "run"}


def _is_approved(decision: Any) -> bool:
    if isinstance(decision, dict):
        return bool(decision.get("approved"))
    if isinstance(decision, bool):
        return decision
    return str(decision).strip().lower() in APPROVE_WORDS


def _timed(name: str, fn: Callable[[AnalystState], dict[str, Any]]) -> Callable[[AnalystState], dict[str, Any]]:
    """Wrap a node so every call adds a trace entry with its duration and a short detail."""

    def wrapped(state: AnalystState) -> dict[str, Any]:
        started = time.perf_counter()
        updates = fn(state) or {}
        entry = {"node": name, "seconds": round(time.perf_counter() - started, 3)}
        entry.update(updates.pop("_trace", {}))
        base = updates.pop("trace", None)
        base = list(state.get("trace") or []) if base is None else list(base)
        updates["trace"] = base + [entry]
        return updates

    return wrapped


def work_summary(state: AnalystState) -> str:
    """Text description of the plan, queries, results and analysis, for the critic and reporter."""
    plan = state.get("plan") or {}
    parts = [f"Plan: {plan.get('reasoning', '')}"]
    for i, res in enumerate(state.get("results") or [], start=1):
        parts.append(
            f"Step {i}: {res['goal']}\nSQL:\n{res['sql']}\nResult ({res['row_count']} rows):\n{preview(res)}"
        )
    analysis = state.get("analysis")
    if analysis:
        if analysis.get("stdout"):
            parts.append(f"Python analysis output:\n{analysis['stdout']}")
        if analysis.get("error"):
            parts.append(f"Python analysis failed: {analysis['error']}")
    return "\n\n".join(parts)


def build_graph(
    llm: LLMClient,
    client: WarehouseClient,
    settings: Settings,
    checkpointer: Any | None = None,
):
    """Compile the analyst graph with its dependencies."""
    agent_cfg = settings.agent
    wh_cfg = settings.warehouse
    charts_dir = settings.resolve(settings.runs_dir) / "charts"
    cache: dict[str, str] = {}

    def get_schema() -> str:
        if "schema" not in cache:
            cache["schema"] = schema_text(client)
        return cache["schema"]

    # ---- nodes -------------------------------------------------------------------------

    def start(state: AnalystState) -> dict[str, Any]:
        get_schema()
        return {
            "plan": None, "step_index": 0, "sql": "", "sql_attempts": 0, "errors": [], "results": [],
            "analysis": None, "critique": None, "revisions": 0, "report": "", "status": "running",
            "history": state.get("history") or [], "trace": [],
            "_trace": {"detail": state["question"]},
        }

    def plan(state: AnalystState) -> dict[str, Any]:
        history = state.get("history") or []
        history_text = ""
        if history:
            turns = "\n".join(f"Q: {h['question']}\nA: {h['answer'][:400]}" for h in history[-3:])
            history_text = f"Earlier in this conversation:\n{turns}\n\n"
        feedback = ""
        critique = state.get("critique")
        if critique and not critique.get("approved"):
            issues = "\n".join(f"- {i}" for i in critique.get("issues", []))
            feedback = f"\nA reviewer rejected the previous attempt. Fix these issues:\n{issues}\n"
        result = llm.structured(
            Plan,
            prompts.SYSTEM,
            prompts.PLAN.format(
                question=state["question"], history=history_text, schema=get_schema(),
                start_date=wh_cfg.start_date, end_date=wh_cfg.end_date, feedback=feedback,
                max_steps=agent_cfg.max_plan_steps,
            ),
            node="plan",
        )
        steps = result.steps[: agent_cfg.max_plan_steps] or []
        plan_dict = result.model_dump()
        plan_dict["steps"] = [s.model_dump() for s in steps] or [{"goal": state["question"]}]
        return {
            "plan": plan_dict, "step_index": 0, "results": [], "sql_attempts": 0, "errors": [],
            "analysis": None,
            "_trace": {"detail": f"{len(plan_dict['steps'])} step(s); analysis={plan_dict['needs_analysis']}"},
        }

    def write_sql(state: AnalystState) -> dict[str, Any]:
        plan_dict = state["plan"] or {}
        steps = plan_dict["steps"]
        idx = state["step_index"]
        previous = ""
        if state.get("results"):
            previous = "\nResults of earlier steps:\n" + "\n\n".join(
                f"Step {i}: {r['goal']}\n{preview(r, 10)}" for i, r in enumerate(state["results"], start=1)
            ) + "\n"
        error = ""
        if state.get("errors"):
            error = (
                f"\nYour previous query for this step failed.\nSQL:\n{state['sql']}\n"
                f"Error: {state['errors'][-1]}\nWrite a corrected query.\n"
            )
        plan_text = "\n".join(f"{i}. {s['goal']}" for i, s in enumerate(steps, start=1))
        draft = llm.structured(
            SQLDraft,
            prompts.SYSTEM,
            prompts.SQL.format(
                question=state["question"], schema=get_schema(), plan=plan_text, step_number=idx + 1,
                goal=steps[idx]["goal"], previous=previous, error=error,
            ),
            node="write_sql",
        )
        attempts = state.get("sql_attempts", 0) + 1
        return {"sql": draft.sql.strip().rstrip(";"), "sql_attempts": attempts,
                "_trace": {"detail": f"step {idx + 1}, attempt {attempts}"}}

    def approve(state: AnalystState) -> dict[str, Any]:
        try:
            cost = client.estimate_cost(state["sql"])
        except ToolError:
            return {"_trace": {"detail": "cost unknown; run_sql will report the error"}}
        rows = cost["estimated_rows_scanned"]
        if rows <= agent_cfg.approval_row_threshold or state.get("auto_approve"):
            return {"_trace": {"detail": f"auto-approved ({rows:,} rows)"}}
        decision = interrupt(
            {"type": "approval", "sql": state["sql"], "estimated_rows_scanned": rows, "tables": cost["tables"],
             "threshold": agent_cfg.approval_row_threshold}
        )
        if _is_approved(decision):
            return {"_trace": {"detail": f"approved by human ({rows:,} rows)"}}
        report = (
            "I did not run the analysis because the query was not approved. "
            f"It would have scanned about {rows:,} rows across {', '.join(cost['tables'])}. "
            "Try narrowing the question, for example to one region or a shorter period."
        )
        return {"status": "rejected", "report": report, "_trace": {"detail": "rejected by human"}}

    def run_sql(state: AnalystState) -> dict[str, Any]:
        plan_dict = state["plan"] or {}
        idx = state["step_index"]
        try:
            result = client.run_query(state["sql"], max_rows=agent_cfg.max_result_rows)
        except ToolError as exc:
            return {"errors": list(state.get("errors") or []) + [str(exc)],
                    "_trace": {"detail": f"error: {str(exc)[:120]}"}}
        record = {"goal": plan_dict["steps"][idx]["goal"], "sql": state["sql"], **result}
        return {
            "results": list(state.get("results") or []) + [record],
            "step_index": idx + 1, "sql_attempts": 0, "errors": [],
            "_trace": {"detail": f"{result['row_count']} rows"},
        }

    def fail(state: AnalystState) -> dict[str, Any]:
        goal = state["plan"]["steps"][state["step_index"]]["goal"]
        report = (
            f"I could not complete the step \"{goal}\" after {state['sql_attempts']} attempts. "
            f"Last error: {state['errors'][-1] if state.get('errors') else 'unknown'}"
        )
        return {"status": "failed", "report": report}

    def analyze(state: AnalystState) -> dict[str, Any]:
        results = state["results"]
        frames_text = "\n\n".join(
            f"df{i} (step {i + 1}: {r['goal']}), columns {r['columns']}:\n{preview(r, 10)}"
            for i, r in enumerate(results)
        )
        error, outcome, code = "", None, ""
        for _attempt in range(2):
            code = llm.structured(
                AnalysisCode,
                prompts.SYSTEM,
                prompts.ANALYSIS.format(question=state["question"], results=frames_text,
                                        chart_idea=(state["plan"] or {}).get("chart_idea") or "none", error=error),
                node="analyze",
            ).code
            outcome = run_analysis(code, frames_from_results(results), timeout_s=agent_cfg.sandbox_timeout_s)
            if outcome.ok:
                break
            error = f"\nYour previous code failed with: {outcome.error}\nFix it.\n"
        chart_path = None
        if outcome and outcome.chart_png:
            charts_dir.mkdir(parents=True, exist_ok=True)
            chart_path = str(charts_dir / f"chart_{uuid.uuid4().hex[:10]}.png")
            Path(chart_path).write_bytes(outcome.chart_png)
        analysis = {"code": code, "stdout": outcome.stdout if outcome else "",
                    "error": outcome.error if outcome else "not run", "chart_path": chart_path}
        return {"analysis": analysis, "_trace": {"detail": "ok" if outcome and outcome.ok else "failed"}}

    def critic(state: AnalystState) -> dict[str, Any]:
        verdict = llm.structured(
            CriticVerdict,
            prompts.SYSTEM,
            prompts.CRITIC.format(question=state["question"], work=work_summary(state)),
            node="critic",
        )
        revise = (not verdict.approved) and state.get("revisions", 0) < agent_cfg.max_revisions
        critique = {**verdict.model_dump(), "revise": revise}
        updates: dict[str, Any] = {"critique": critique,
                                   "_trace": {"detail": "approved" if verdict.approved else f"{len(verdict.issues)} issue(s)"}}
        if revise:
            updates["revisions"] = state.get("revisions", 0) + 1
        return updates

    def report(state: AnalystState) -> dict[str, Any]:
        text = llm.text(prompts.SYSTEM, prompts.REPORT.format(question=state["question"], work=work_summary(state)),
                        node="report")
        critique = state.get("critique") or {}
        if critique and not critique.get("approved"):
            issues = "; ".join(critique.get("issues", []))
            text += f"\n\n> Reviewer note: this answer may be incomplete ({issues})."
        history = list(state.get("history") or []) + [{"question": state["question"], "answer": text}]
        return {"report": text, "status": "done", "history": history}

    # ---- routing -----------------------------------------------------------------------

    def after_approve(state: AnalystState) -> str:
        return END if state.get("status") == "rejected" else "run_sql"

    def after_run_sql(state: AnalystState) -> str:
        if state.get("errors"):
            return "write_sql" if state["sql_attempts"] < agent_cfg.max_sql_attempts else "fail"
        if state["step_index"] < len(state["plan"]["steps"]):
            return "write_sql"
        return "analyze" if state["plan"].get("needs_analysis") else "critic"

    def after_critic(state: AnalystState) -> str:
        return "plan" if state["critique"].get("revise") else "report"

    graph = StateGraph(AnalystState)
    for name, fn in [("start", start), ("plan", plan), ("write_sql", write_sql), ("approve", approve),
                     ("run_sql", run_sql), ("fail", fail), ("analyze", analyze), ("critic", critic),
                     ("report", report)]:
        graph.add_node(name, _timed(name, fn))
    graph.add_edge(START, "start")
    graph.add_edge("start", "plan")
    graph.add_edge("plan", "write_sql")
    graph.add_edge("write_sql", "approve")
    graph.add_conditional_edges("approve", after_approve, ["run_sql", END])
    graph.add_conditional_edges("run_sql", after_run_sql, ["write_sql", "fail", "analyze", "critic"])
    graph.add_edge("analyze", "critic")
    graph.add_conditional_edges("critic", after_critic, ["plan", "report"])
    graph.add_edge("fail", END)
    graph.add_edge("report", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


# ---- convenience wrapper ---------------------------------------------------------------


@dataclass
class RunResult:
    thread_id: str
    state: dict[str, Any]
    pending_approval: dict[str, Any] | None = None
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def answer_table(self) -> dict[str, Any] | None:
        results = self.state.get("results") or []
        return results[-1] if results else None


def sqlite_checkpointer(path: Path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


class AnalystAgent:
    """Ask questions, resume after approval, and stream progress."""

    def __init__(self, llm: LLMClient, client: WarehouseClient, settings: Settings, checkpointer: Any | None = None):
        self.llm = llm
        self.client = client
        self.settings = settings
        self.graph = build_graph(llm, client, settings, checkpointer)

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 150}

    def _finish(self, thread_id: str, before: dict[str, int], started: float) -> RunResult:
        snapshot = self.graph.get_state(self._config(thread_id))
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        after = self.llm.usage.snapshot()
        usage = {k: after[k] - before.get(k, 0) for k in after}
        return RunResult(thread_id, dict(snapshot.values), pending, usage, round(time.perf_counter() - started, 2))

    def ask(self, question: str, thread_id: str | None = None, auto_approve: bool = False) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex[:12]
        before, started = self.llm.usage.snapshot(), time.perf_counter()
        self.graph.invoke({"question": question, "auto_approve": auto_approve}, self._config(thread_id))
        return self._finish(thread_id, before, started)

    def resume(self, thread_id: str, decision: Any) -> RunResult:
        before, started = self.llm.usage.snapshot(), time.perf_counter()
        self.graph.invoke(Command(resume=decision), self._config(thread_id))
        return self._finish(thread_id, before, started)

    def stream(self, question: str | None, thread_id: str, auto_approve: bool = False,
               resume: Any = None) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield (node_name, update) as each node finishes. Pass resume to continue after approval."""
        payload: Any = Command(resume=resume) if resume is not None else {"question": question, "auto_approve": auto_approve}
        for chunk in self.graph.stream(payload, self._config(thread_id), stream_mode="updates"):
            for node, update in chunk.items():
                yield node, update if isinstance(update, dict) else {"value": update}

    def state(self, thread_id: str) -> RunResult:
        return self._finish(thread_id, self.llm.usage.snapshot(), time.perf_counter())
