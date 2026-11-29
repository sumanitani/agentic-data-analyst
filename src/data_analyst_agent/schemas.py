"""Structured outputs the LLM must return at each step of the graph."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    goal: str = Field(description="What this query must find out, in one sentence.")


class Plan(BaseModel):
    """The analyst's plan for answering the question."""

    reasoning: str = Field(description="One or two sentences on how you will answer the question.")
    steps: list[PlanStep] = Field(
        description="1 to 3 SQL steps. The LAST step must return the table that directly answers the question."
    )
    needs_analysis: bool = Field(
        description="True if Python is needed after SQL, e.g. for a chart, statistics or a trend test."
    )
    chart_idea: str | None = Field(default=None, description="Chart to draw, if one would help. Otherwise null.")


class SQLDraft(BaseModel):
    """One read-only DuckDB query."""

    sql: str = Field(description="A single DuckDB SELECT statement. No semicolons, no comments.")
    explanation: str = Field(description="One sentence on what the query returns.")


class AnalysisCode(BaseModel):
    """Python code that analyses the query results."""

    code: str = Field(
        description=(
            "Python code. DataFrames df0, df1, ... hold the step results (df is the last one). "
            "pandas as pd, numpy as np, matplotlib.pyplot as plt and scipy.stats as stats are imported. "
            "print() the key numbers. Call save_chart() once if you draw a chart. "
            "Do not read or write files, and do not import other modules."
        )
    )


class CriticVerdict(BaseModel):
    """Independent check of the work before it is reported."""

    approved: bool = Field(description="True if the results correctly and fully answer the question.")
    issues: list[str] = Field(default_factory=list, description="Specific problems found. Empty if approved.")
