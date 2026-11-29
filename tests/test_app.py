"""Smoke test of the Streamlit UI with the offline ScriptedLLM (no API key needed)."""

from pathlib import Path

import pytest

from data_analyst_agent import factory
from data_analyst_agent.graph import AnalystAgent
from data_analyst_agent.llm import ScriptedLLM

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def scripted_app(monkeypatch, settings, client):
    from streamlit.testing.v1 import AppTest

    llm = ScriptedLLM({
        "plan": [{"reasoning": "Count by region.", "steps": [{"goal": "Customers per region"}],
                  "needs_analysis": False, "chart_idea": None}],
        "write_sql": [{"sql": "SELECT region, count(*) AS n FROM customers GROUP BY 1", "explanation": ""}],
        "critic": [{"approved": True, "issues": []}],
        "report": ["**The West** has the most customers."],
    })
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("data_analyst_agent.config.load_settings", lambda *a, **k: settings)
    monkeypatch.setattr(factory, "make_agent", lambda *a, **k: AnalystAgent(llm, client, settings))
    return AppTest.from_file(str(APP), default_timeout=60)


def test_chat_round_trip(scripted_app):
    at = scripted_app.run()
    assert not at.exception
    at.chat_input[0].set_value("How many customers per region?").run()
    assert not at.exception
    assert any("The West" in m.markdown[0].value for m in at.chat_message if m.markdown)
