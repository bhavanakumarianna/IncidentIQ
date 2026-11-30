"""
test_api.py - Tests for the HTTP endpoints (with a fake agent behind them).
"""

import pytest
from fastapi.testclient import TestClient

from app.agent import IncidentAgent
from app.main import create_app
from tests.conftest import FakeClaudeClient, final_answer, reply, text


@pytest.fixture
def make_client(toolbox):
    """Build a TestClient whose agent uses a FakeClaudeClient with given replies."""

    def _make(replies):
        agent = IncidentAgent(FakeClaudeClient(replies), toolbox, model="claude-opus-5-5")
        # `with` runs the app's startup (lifespan) code.
        return TestClient(create_app(agent=agent))

    return _make


def test_health(make_client):
    with make_client([]) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "incidents_indexed": 20}


def test_analyze_returns_root_cause_evidence_and_fix_steps(make_client):
    with make_client([final_answer()]) as client:
        response = client.post(
            "/incidents/analyze",
            json={"logs": "ERROR HikariPool-1 - Connection is not available", "service": "checkout-api"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["root_cause"] == "Connection pool exhausted"
    assert body["evidence"]
    assert body["fix_steps"]
    assert body["similar_incidents"] == ["INC-001"]


@pytest.mark.parametrize("payload", [{}, {"logs": ""}, {"logs": 123}])
def test_analyze_rejects_invalid_input(make_client, payload):
    with make_client([]) as client:
        response = client.post("/incidents/analyze", json=payload)

    assert response.status_code == 422


def test_analyze_returns_502_when_agent_fails(make_client):
    with make_client([reply("refusal", text(""))]) as client:
        response = client.post("/incidents/analyze", json={"logs": "ERROR something"})

    assert response.status_code == 502
    assert "declined" in response.json()["detail"]
