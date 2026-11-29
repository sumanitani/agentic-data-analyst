"""Evaluation harness: execution accuracy on questions with gold SQL, plus cost and speed.

Matching rule (lenient on presentation, strict on numbers):
- every gold column must appear in the agent's table (any name, any position; extra columns allowed),
- the rows must match as a multiset (or in order when `ordered: true`),
- numbers match within 1% relative or 0.01 absolute; text matches case-insensitively.
- If the gold answer is a single row, a longer agent table counts when its FIRST row matches
  (for example, the agent returned all regions sorted with the right one on top).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import Settings
from .graph import AnalystAgent
from .llm import ScriptedLLM

REL_TOL, ABS_TOL = 0.01, 0.01


def _norm(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, (datetime, date)):
        return value.isoformat()[:10]
    text = str(value).strip()
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":  # ISO date or timestamp
        return text[:10]
    try:
        return float(text)
    except ValueError:
        return text.lower()


def _eq(a: Any, b: Any) -> bool:
    a, b = _norm(a), _norm(b)
    a = float(a) if isinstance(a, bool) else a
    b = float(b) if isinstance(b, bool) else b
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return a == b


def _rows_match(gold_rows: list[tuple], agent_rows: list[tuple], ordered: bool) -> bool:
    if len(gold_rows) != len(agent_rows):
        return False
    if ordered:
        return all(all(_eq(g, a) for g, a in zip(gr, ar, strict=True)) for gr, ar in zip(gold_rows, agent_rows, strict=True))
    unused = list(range(len(agent_rows)))
    for gr in gold_rows:
        hit = next((j for j in unused if all(_eq(g, a) for g, a in zip(gr, agent_rows[j], strict=True))), None)
        if hit is None:
            return False
        unused.remove(hit)
    return True


def _candidate_columns(gold_col: list, agent_cols: list[list]) -> list[int]:
    """Agent columns whose values could be this gold column (same multiset of values)."""
    out = []
    for j, col in enumerate(agent_cols):
        if len(col) != len(gold_col):
            continue
        if _rows_match([(v,) for v in gold_col], [(v,) for v in col], ordered=False):
            out.append(j)
    return out


def results_match(gold: dict, agent: dict | None, ordered: bool = False) -> bool:
    """True if the agent's result contains the gold result. Both are {'columns', 'rows'}."""
    if not agent or (not agent.get("rows") and gold.get("rows")):
        return False
    g_rows, a_rows = [tuple(r) for r in gold["rows"]], [tuple(r) for r in agent["rows"]]
    if len(g_rows) == 1 and len(a_rows) > 1:
        a_rows = a_rows[:1]
    if len(g_rows) != len(a_rows):
        return False
    if not g_rows:
        return True
    n_gold_cols = len(gold["columns"])
    agent_cols = [list(c) for c in zip(*a_rows, strict=True)]
    gold_cols = [list(c) for c in zip(*g_rows, strict=True)]
    candidates = [_candidate_columns(gc, agent_cols) for gc in gold_cols]
    if any(not c for c in candidates):
        return False

    # Try column assignments (small search: tables in this eval have few columns).
    def assign(i: int, used: set[int], chosen: list[int]) -> bool:
        if i == n_gold_cols:
            projected = [tuple(row[j] for j in chosen) for row in a_rows]
            return _rows_match(g_rows, projected, ordered)
        for j in candidates[i]:
            if j not in used and assign(i + 1, used | {j}, chosen + [j]):
                return True
        return False

    return assign(0, set(), [])


@dataclass
class EvalRecord:
    id: str
    difficulty: str
    question: str
    correct: bool
    status: str
    sql: str | None
    sql_attempts: int
    revisions: int
    seconds: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


def load_questions(path: Path) -> list[dict[str, Any]]:
    return yaml.safe_load(path.read_text())


def oracle_llm(questions: list[dict[str, Any]]) -> ScriptedLLM:
    """A fake LLM that always writes the gold SQL. Used to test the harness itself, not a model."""
    by_question = {q["question"]: q["gold_sql"].strip() for q in questions}

    def sql_for(prompt: str) -> dict[str, str]:
        question = prompt.split("\n", 1)[0].removeprefix("Question: ").strip()
        return {"sql": by_question[question], "explanation": "gold query"}

    return ScriptedLLM(
        {
            "plan": [{"reasoning": "One query answers this.", "steps": [{"goal": "Answer the question"}],
                      "needs_analysis": False, "chart_idea": None}],
            "write_sql": [sql_for],
            "critic": [{"approved": True, "issues": []}],
            "report": ["(oracle run: no report)"],
        }
    )


def bootstrap_ci(values: list[bool], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    arr = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_eval(agent: AnalystAgent, questions: list[dict[str, Any]], gold_runner, settings: Settings,
             label: str) -> dict[str, Any]:
    """Run every question through the agent and score it against the gold SQL result."""
    records: list[EvalRecord] = []
    for q in questions:
        gold = gold_runner(q["gold_sql"])
        started = time.perf_counter()
        try:
            run = agent.ask(q["question"], thread_id=f"eval-{q['id']}-{int(time.time())}", auto_approve=True)
            table = run.answer_table
            state = run.state
            records.append(EvalRecord(
                id=q["id"], difficulty=q["difficulty"], question=q["question"],
                correct=results_match(gold, table, ordered=bool(q.get("ordered"))),
                status=state.get("status", "unknown"), sql=table["sql"] if table else None,
                sql_attempts=sum(1 for t in state.get("trace", []) if t["node"] == "write_sql"),
                revisions=state.get("revisions", 0), seconds=round(time.perf_counter() - started, 2),
                input_tokens=run.usage.get("input_tokens", 0), output_tokens=run.usage.get("output_tokens", 0),
            ))
        except Exception as exc:  # one bad question should not stop the run
            records.append(EvalRecord(
                id=q["id"], difficulty=q["difficulty"], question=q["question"], correct=False, status="error",
                sql=None, sql_attempts=0, revisions=0, seconds=round(time.perf_counter() - started, 2),
                input_tokens=0, output_tokens=0, error=f"{type(exc).__name__}: {exc}"[:300],
            ))
        print(f"  {q['id']:>4}  {'PASS' if records[-1].correct else 'FAIL'}  {records[-1].seconds:>6.1f}s  {q['question'][:70]}")

    correct = [r.correct for r in records]
    lo, hi = bootstrap_ci(correct)
    by_diff = {}
    for diff in ("easy", "medium", "hard"):
        subset = [r.correct for r in records if r.difficulty == diff]
        if subset:
            by_diff[diff] = {"n": len(subset), "accuracy": round(float(np.mean(subset)), 3)}
    total_in = sum(r.input_tokens for r in records)
    total_out = sum(r.output_tokens for r in records)
    cfg = settings.llm
    cost = None
    if cfg.price_per_mtok_input is not None and cfg.price_per_mtok_output is not None:
        cost = round((total_in * cfg.price_per_mtok_input + total_out * cfg.price_per_mtok_output) / 1e6, 4)
    summary = {
        "label": label,
        "model": f"{cfg.provider}:{cfg.model}" if label != "oracle" else "oracle (gold SQL, harness check)",
        "n_questions": len(records),
        "accuracy": round(float(np.mean(correct)), 3) if records else None,
        "accuracy_95ci": [round(lo, 3), round(hi, 3)],
        "by_difficulty": by_diff,
        "self_corrected": sum(1 for r in records if r.sql_attempts > 1 and r.correct),
        "median_seconds": round(float(np.median([r.seconds for r in records])), 2) if records else None,
        "mean_input_tokens": round(total_in / max(len(records), 1)),
        "mean_output_tokens": round(total_out / max(len(records), 1)),
        "total_cost_usd": cost,
    }
    return {"summary": summary, "records": [asdict(r) for r in records]}


def write_reports(result: dict[str, Any], reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    label = result["summary"]["label"]
    json_path = reports_dir / f"eval_{label}.json"
    json_path.write_text(json.dumps(result, indent=2, default=str))
    s = result["summary"]
    lines = [
        f"# Evaluation: {s['model']}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Questions | {s['n_questions']} |",
        f"| Execution accuracy | {s['accuracy']:.1%} (95% CI {s['accuracy_95ci'][0]:.1%} to {s['accuracy_95ci'][1]:.1%}) |",
    ]
    for diff, d in s["by_difficulty"].items():
        lines.append(f"| Accuracy, {diff} (n={d['n']}) | {d['accuracy']:.1%} |")
    lines += [
        f"| Correct after self-correcting a failed query | {s['self_corrected']} |",
        f"| Median seconds per question | {s['median_seconds']} |",
        f"| Mean tokens per question (in / out) | {s['mean_input_tokens']:,} / {s['mean_output_tokens']:,} |",
        f"| Total cost (USD) | {s['total_cost_usd'] if s['total_cost_usd'] is not None else 'set prices in config to compute'} |",
        "",
        "## Failures",
        "",
    ]
    fails = [r for r in result["records"] if not r["correct"]]
    lines += [f"- `{r['id']}` {r['question']} (status: {r['status']}{', ' + r['error'] if r['error'] else ''})" for r in fails] or ["None."]
    md_path = reports_dir / f"eval_{label}.md"
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path
