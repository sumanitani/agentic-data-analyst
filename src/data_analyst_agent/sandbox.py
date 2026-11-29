"""Run model-written analysis code with guard rails.

Defence in layers:
1. An AST allow-list rejects imports outside a small data stack, file and process access,
   dynamic code execution and dunder attribute tricks before anything runs.
2. The code runs in a separate Python process with a timeout, a temporary working directory
   and a minimal environment (no API keys).

This is enough for a local portfolio project. A production deployment should add an
OS-level sandbox (container, gVisor, Firecracker or a hosted code sandbox).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ALLOWED_IMPORTS = {"math", "statistics", "datetime", "json", "numpy", "pandas", "scipy", "matplotlib"}
BLOCKED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "help", "exit", "quit", "memoryview",
}
ALLOWED_TO_METHODS = {
    "to_string", "to_dict", "to_list", "to_numpy", "to_frame", "to_datetime", "to_period",
    "to_timestamp", "to_numeric", "to_records", "to_pydatetime", "to_timedelta",
}
BLOCKED_ATTRS = {"savefig", "system", "popen", "remove", "unlink", "rmdir", "mkdir", "chdir"}

PRELUDE = """
import json, math, statistics, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

_frames = json.load(open("frames.json"))
_dfs = [pd.DataFrame(f["rows"], columns=f["columns"]) for f in _frames]
for _i, _d in enumerate(_dfs):
    globals()[f"df{_i}"] = _d
df = _dfs[-1] if _dfs else pd.DataFrame()

def save_chart(fig=None):
    (fig or plt.gcf()).savefig("chart.png", dpi=150, bbox_inches="tight")

del _frames, _i, _d
"""


class SandboxViolation(ValueError):
    """The code uses something the sandbox does not allow."""


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    error: str | None
    chart_png: bytes | None


def check_code(code: str) -> None:
    """Raise SandboxViolation if the code is not allowed to run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxViolation(f"Syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxViolation(f"Import of '{alias.name}' is not allowed.")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise SandboxViolation(f"Import from '{node.module}' is not allowed.")
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise SandboxViolation(f"Use of '{node.id}' is not allowed.")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__"):
                raise SandboxViolation(f"Dunder attribute '{attr}' is not allowed.")
            if attr.startswith("read_") or attr in BLOCKED_ATTRS:
                raise SandboxViolation(f"'{attr}' is not allowed; files are off limits.")
            if attr.startswith("to_") and attr not in ALLOWED_TO_METHODS:
                raise SandboxViolation(f"'{attr}' is not allowed; files are off limits.")


def run_analysis(code: str, frames: list[dict], timeout_s: int = 30) -> SandboxResult:
    """Check and run analysis code. `frames` are query results with 'columns' and 'rows'."""
    try:
        check_code(code)
    except SandboxViolation as exc:
        return SandboxResult(ok=False, stdout="", error=str(exc), chart_png=None)

    with tempfile.TemporaryDirectory(prefix="analyst-sandbox-") as tmp:
        work = Path(tmp)
        (work / "frames.json").write_text(json.dumps(frames, default=str))
        (work / "script.py").write_text(PRELUDE + "\n# --- model code ---\n" + code)
        env = {"PATH": os.environ.get("PATH", ""), "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(work)}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "script.py"],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(ok=False, stdout="", error=f"Timed out after {timeout_s}s", chart_png=None)
        chart = work / "chart.png"
        chart_png = chart.read_bytes() if chart.exists() else None
        if proc.returncode != 0:
            err = proc.stderr.strip().splitlines()
            return SandboxResult(ok=False, stdout=proc.stdout[-4000:], error="\n".join(err[-6:]), chart_png=chart_png)
        return SandboxResult(ok=True, stdout=proc.stdout[-4000:], error=None, chart_png=chart_png)


def frames_from_results(results: list[dict]) -> list[dict]:
    return [{"columns": r["columns"], "rows": r["rows"]} for r in results]


def preview(result: dict, n: int = 15) -> str:
    """Small text preview of a query result for prompts."""
    df = pd.DataFrame(result["rows"], columns=result["columns"])
    text = df.head(n).to_string(index=False, max_colwidth=40)
    more = f"\n... {result['row_count'] - n} more rows" if result["row_count"] > n else ""
    if result.get("truncated"):
        more += " (result truncated at the row cap)"
    return text + more
