"""Streamlit chat UI for the AI data analyst.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from data_analyst_agent.config import load_settings
from data_analyst_agent.factory import make_agent

st.set_page_config(page_title="AI Data Analyst", page_icon=":bar_chart:", layout="wide")
settings = load_settings()

KEY_FOR_PROVIDER = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
NODE_LABELS = {
    "start": "Reading the warehouse schema",
    "plan": "Planning the analysis",
    "write_sql": "Writing SQL",
    "approve": "Checking query cost",
    "run_sql": "Running SQL through the MCP server",
    "analyze": "Running Python analysis",
    "critic": "Reviewing the work",
    "report": "Writing the answer",
    "fail": "Stopping after repeated errors",
}

# ---- preflight checks ------------------------------------------------------------------
if not settings.resolve(settings.warehouse.path).exists():
    st.error("The warehouse does not exist yet. Run `make data` (or `analyst build-warehouse`) first.")
    st.stop()
key_name = KEY_FOR_PROVIDER.get(settings.llm.provider)
if key_name and not os.getenv(key_name):
    st.error(f"Set {key_name} in your `.env` file to use {settings.llm.provider}.")
    st.stop()


@st.cache_resource
def get_agent():
    return make_agent(settings, persistent=True)


agent = get_agent()
ss = st.session_state
ss.setdefault("thread_id", uuid.uuid4().hex[:12])
ss.setdefault("messages", [])
ss.setdefault("pending", None)

# ---- sidebar ---------------------------------------------------------------------------
with st.sidebar:
    st.header("AI Data Analyst")
    st.caption("LangGraph agent + MCP warehouse server")
    st.write(f"**Model:** `{settings.llm.provider}:{settings.llm.model}`")
    st.write(f"**Approval limit:** {settings.agent.approval_row_threshold:,} rows scanned")
    auto_approve = st.toggle("Auto-approve expensive queries", value=False)
    if st.button("New conversation"):
        ss.thread_id, ss.messages, ss.pending = uuid.uuid4().hex[:12], [], None
        st.rerun()
    st.caption(f"Thread: `{ss.thread_id}`")
    st.divider()
    st.markdown(
        "**Try asking**\n"
        "- Which region grew slowest in Q3 2025 versus Q3 2024, and why?\n"
        "- What happened to jacket returns in 2025?\n"
        "- How has the share of mobile orders changed? Show a chart.\n"
        "- What were our top 5 products by revenue last year?"
    )


def render_details(msg: dict) -> None:
    tabs = st.tabs(["SQL and data", "Chart", "Review", "Trace"])
    with tabs[0]:
        for i, res in enumerate(msg.get("results", []), start=1):
            st.markdown(f"**Step {i}: {res['goal']}**")
            st.code(res["sql"], language="sql")
            st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True)
        if msg.get("analysis_stdout"):
            st.markdown("**Python analysis output**")
            st.code(msg["analysis_stdout"])
    with tabs[1]:
        chart = msg.get("chart_path")
        if chart and Path(chart).exists():
            st.image(chart)
        else:
            st.caption("No chart for this answer.")
    with tabs[2]:
        critique = msg.get("critique") or {}
        if critique:
            st.write("Approved" if critique.get("approved") else "Issues found:")
            for issue in critique.get("issues", []):
                st.write(f"- {issue}")
    with tabs[3]:
        st.dataframe(pd.DataFrame(msg.get("trace", [])), hide_index=True)
        usage = msg.get("usage", {})
        st.caption(
            f"{usage.get('calls', 0)} LLM calls, {usage.get('input_tokens', 0):,} input and "
            f"{usage.get('output_tokens', 0):,} output tokens"
        )


def run_agent(question: str | None = None, resume: str | None = None) -> None:
    before = agent.llm.usage.snapshot()
    with st.status("Working on it...", expanded=True) as status:
        for node, update in agent.stream(question, ss.thread_id, auto_approve=auto_approve, resume=resume):
            trace = update.get("trace") if isinstance(update, dict) else None
            if node in NODE_LABELS and trace:
                detail = trace[-1].get("detail", "")
                status.write(f"{NODE_LABELS[node]}" + (f": {detail}" if detail else ""))
        result = agent.state(ss.thread_id)
        if result.pending_approval:
            status.update(label="Waiting for your approval", state="running")
        else:
            status.update(label="Done", state="complete", expanded=False)
    if result.pending_approval:
        ss.pending = result.pending_approval
        return
    after = agent.llm.usage.snapshot()
    state = result.state
    analysis = state.get("analysis") or {}
    ss.messages.append({
        "role": "assistant",
        "content": state.get("report", ""),
        "results": state.get("results", []),
        "analysis_stdout": analysis.get("stdout"),
        "chart_path": analysis.get("chart_path"),
        "critique": state.get("critique"),
        "trace": state.get("trace", []),
        "usage": {k: after[k] - before.get(k, 0) for k in after},
    })


# ---- conversation ----------------------------------------------------------------------
st.title("Ask Acme's data a question")
for msg in ss.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander("How I got this answer"):
                render_details(msg)

if ss.pending:
    info = ss.pending
    with st.chat_message("assistant"):
        st.warning(
            f"This query would scan about {info['estimated_rows_scanned']:,} rows "
            f"(limit {info['threshold']:,}) across {', '.join(info['tables'])}. Run it?"
        )
        st.code(info["sql"], language="sql")
        col1, col2 = st.columns(2)
        decision = "approve" if col1.button("Approve and run", type="primary") else None
        decision = "reject" if col2.button("Reject") else decision
    if decision:
        ss.pending = None
        run_agent(resume=decision)
        st.rerun()

if prompt := st.chat_input("Ask a business question", disabled=bool(ss.pending)):
    ss.messages.append({"role": "user", "content": prompt})
    run_agent(question=prompt)
    st.rerun()
