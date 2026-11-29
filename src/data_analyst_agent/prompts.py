"""Prompts for each node. Kept in one place so they are easy to review and version."""

SYSTEM = (
    "You are a senior data analyst at Acme Outdoor Co., an outdoor-gear retailer. You answer business "
    "questions with SQL on a DuckDB warehouse. Be precise: use only the tables and columns in the schema, "
    "count sales from completed orders only (orders.status = 'completed') unless asked otherwise, and "
    "interpret relative dates (\"last quarter\", \"this year\") relative to the latest date in the data, "
    "not today's date."
)

PLAN = """Question: {question}

{history}Warehouse schema:
{schema}

Data covers {start_date} to {end_date}.
{feedback}
Make a plan of 1 to {max_steps} SQL steps. Simple questions need exactly 1 step. Use extra steps only to
explain a result (for example, a breakdown that shows why a number changed). The LAST step must return
the table that directly answers the question."""

SQL = """Question: {question}

Warehouse schema:
{schema}

Plan:
{plan}

Write the DuckDB query for step {step_number}: {goal}
{previous}{error}
Rules: one SELECT statement, no semicolons, no comments, explicit column aliases, ORDER BY when order
matters, round money to 2 decimals. Return at most a few hundred rows; aggregate instead of listing raw rows."""

ANALYSIS = """Question: {question}

Query results (available as DataFrames):
{results}

Chart idea: {chart_idea}
{error}
Write Python that prints the key numbers needed to answer the question (growth rates, shares,
differences, a statistical test if useful) and, if a chart helps, draws ONE clear chart with a title
and labelled axes, then calls save_chart()."""

CRITIC = """You are reviewing a junior analyst's work before it goes to an executive.

Question: {question}

{work}

Check: Do the queries answer exactly what was asked (right metric, filters, time period, grouping)?
Are there obvious errors (double counting from joins, cancelled orders included, wrong date logic)?
Approve if the work is correct and complete. Otherwise list specific, fixable issues."""

REPORT = """Question: {question}

{work}

Write a short answer for a busy executive in markdown:
- Start with a one-sentence direct answer that includes the key number(s).
- Then 2 to 4 bullets with supporting evidence and likely reasons, quoting numbers from the results.
- End with one recommended next step.
Use only numbers that appear in the results above. Keep it under 150 words."""
