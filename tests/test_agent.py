"""
test_agent.py - Tests for the Claude tool-calling loop (with a fake Claude).
"""

import json

import pytest

from app.agent import AgentError, IncidentAgent
from app.schemas import AnalyzeRequest
from tests.conftest import FakeClaudeClient, final_answer, reply, text, tool_use

REQUEST = AnalyzeRequest(
    logs="ERROR HikariPool-1 - Connection is not available, request timed out after 30000ms",
    service="checkout-api",
)


def make_agent(toolbox, replies, max_steps=8):
    client = FakeClaudeClient(replies)
    return IncidentAgent(client, toolbox, model="claude-opus-5-5", max_steps=max_steps), client


def test_agent_runs_tools_then_returns_final_answer(toolbox):
    agent, client = make_agent(
        toolbox,
        [
            # Step 1: Claude calls two tools at once.
            reply(
                "tool_use",
                tool_use("t1", "analyze_logs", {"keywords": ["HikariPool"]}),
                tool_use("t2", "search_similar_incidents", {"query": "connection pool timeout", "top_k": 2}),
            ),
            # Step 2: Claude asks for a runbook.
            reply("tool_use", tool_use("t3", "suggest_runbook", {"category": "db_connection_pool_exhaustion"})),
            # Step 3: final JSON answer.
            final_answer(),
        ],
    )

    result = agent.analyze(REQUEST)

    assert result.root_cause == "Connection pool exhausted"
    assert result.similar_incidents == ["INC-001"]
    assert len(client.calls) == 3

    # Both results of the parallel tool calls go back in ONE user message.
    tool_results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in tool_results] == ["t1", "t2"]
    analysis = json.loads(tool_results[0]["content"])
    assert analysis["keyword_matches"]["HikariPool"]["count"] == 1  # used the request's logs


def test_agent_sends_tools_model_and_incident_to_claude(toolbox):
    agent, client = make_agent(toolbox, [final_answer()])
    agent.analyze(REQUEST)

    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert {t["name"] for t in call["tools"]} == {
        "search_similar_incidents",
        "analyze_logs",
        "suggest_runbook",
    }
    first_message = call["messages"][0]["content"]
    assert "<service>checkout-api</service>" in first_message
    assert "HikariPool-1" in first_message
    assert call["output_config"]["format"]["type"] == "json_schema"


def test_tool_errors_are_reported_back_to_claude(toolbox):
    agent, client = make_agent(
        toolbox,
        [
            reply("tool_use", tool_use("t1", "suggest_runbook", {"category": "not-a-category"})),
            final_answer(),
        ],
    )
    agent.analyze(REQUEST)

    error_result = client.calls[1]["messages"][-1]["content"][0]
    assert error_result["is_error"] is True
    assert "Unknown category" in error_result["content"]


def test_agent_stops_after_max_steps(toolbox):
    endless_tool_calls = [
        reply("tool_use", tool_use(f"t{i}", "analyze_logs", {"keywords": []})) for i in range(3)
    ]
    agent, _ = make_agent(toolbox, endless_tool_calls, max_steps=3)

    with pytest.raises(AgentError, match="did not finish within 3 steps"):
        agent.analyze(REQUEST)


@pytest.mark.parametrize(
    "stop_reason, message",
    [("refusal", "declined"), ("max_tokens", "token limit")],
)
def test_agent_raises_on_refusal_or_truncation(toolbox, stop_reason, message):
    agent, _ = make_agent(toolbox, [reply(stop_reason, text("partial"))])

    with pytest.raises(AgentError, match=message):
        agent.analyze(REQUEST)


def test_agent_raises_on_invalid_final_json(toolbox):
    agent, _ = make_agent(toolbox, [reply("end_turn", text("not json"))])

    with pytest.raises(AgentError, match="not valid JSON"):
        agent.analyze(REQUEST)
