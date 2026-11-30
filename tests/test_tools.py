"""
test_tools.py - Tests for the dataset, FAISS search, and the 3 tools.
"""

import json

import pytest

from app.tools import ToolError, analyze_logs
from tests.conftest import DATA_DIR

SAMPLE_LOGS = """\
2026-11-30T10:00:01Z INFO  checkout-api started
2026-11-30T10:05:12Z WARN  HikariPool-1 - Pool stats (total=20, active=20, idle=0, waiting=97)
2026-11-30T10:05:13Z ERROR HikariPool-1 - Connection is not available, request timed out after 30000ms
2026-11-30T10:05:14Z ERROR HikariPool-1 - Connection is not available, request timed out after 30001ms
2026-11-30T10:05:15Z ERROR POST /checkout 500 Internal Server Error
"""


# --- Dataset -----------------------------------------------------------------


def test_dataset_has_20_incidents_with_matching_runbooks():
    incidents = json.loads((DATA_DIR / "incidents.json").read_text())["incidents"]
    runbooks = json.loads((DATA_DIR / "runbooks.json").read_text())["runbooks"]

    assert len(incidents) == 20
    assert len({i["id"] for i in incidents}) == 20  # IDs are unique
    for incident in incidents:
        assert incident["category"] in runbooks  # every category has a runbook


# --- search_similar_incidents (FAISS) ------------------------------------------


def test_vector_store_indexes_all_incidents(store):
    assert store.size == 20


def test_search_returns_closest_incident_first(store):
    results = store.search("Java heap space OutOfMemoryError GC overhead limit exceeded", top_k=3)

    assert len(results) == 3
    assert results[0]["id"] == "INC-004"
    assert results[0]["similarity"] >= results[1]["similarity"]  # sorted by score


def test_search_tool_clamps_top_k(toolbox):
    result = toolbox.run("search_similar_incidents", {"query": "disk full", "top_k": 50}, logs="")
    assert len(result["matches"]) == 5


# --- analyze_logs --------------------------------------------------------------


def test_analyze_logs_counts_levels_and_groups_errors():
    result = analyze_logs(SAMPLE_LOGS, keywords=[])

    assert result["total_lines"] == 5
    assert result["level_counts"] == {"INFO": 1, "WARN": 1, "ERROR": 3}
    # The two "Connection is not available" lines differ only by numbers -> grouped.
    assert result["top_errors"][0]["count"] == 2
    assert "Connection is not available" in result["first_error"]


def test_analyze_logs_detects_signals_and_time_range():
    result = analyze_logs(SAMPLE_LOGS, keywords=[])

    assert "connection_pool" in result["signals"]
    assert "timeout" in result["signals"]
    assert "http_5xx" in result["signals"]
    assert "out_of_memory" not in result["signals"]
    assert result["time_range"] == {"start": "2026-11-30T10:00:01Z", "end": "2026-11-30T10:05:15Z"}


def test_analyze_logs_keyword_search_is_case_insensitive():
    result = analyze_logs(SAMPLE_LOGS, keywords=["waiting", "redis"])

    assert result["keyword_matches"]["waiting"]["count"] == 1
    assert result["keyword_matches"]["redis"]["count"] == 0


def test_analyze_logs_handles_logs_without_timestamps_or_errors():
    result = analyze_logs("just some text\n\n", keywords=[])

    assert result["total_lines"] == 1
    assert result["first_error"] is None
    assert result["time_range"] is None


def test_analyze_logs_tool_uses_request_logs(toolbox):
    result = toolbox.run("analyze_logs", {"keywords": []}, logs=SAMPLE_LOGS)
    assert result["total_lines"] == 5


# --- suggest_runbook -------------------------------------------------------------


def test_suggest_runbook_returns_steps(toolbox):
    result = toolbox.run("suggest_runbook", {"category": "disk_full"}, logs="")

    assert result["category"] == "disk_full"
    assert len(result["steps"]) > 0


def test_suggest_runbook_rejects_unknown_category(toolbox):
    with pytest.raises(ToolError, match="Unknown category"):
        toolbox.run("suggest_runbook", {"category": "aliens"}, logs="")


def test_runbook_categories_are_an_enum_in_the_tool_schema(toolbox):
    schema = next(t for t in toolbox.definitions if t["name"] == "suggest_runbook")
    assert schema["input_schema"]["properties"]["category"]["enum"] == sorted(toolbox.runbooks)


def test_unknown_tool_raises(toolbox):
    with pytest.raises(ToolError, match="Unknown tool"):
        toolbox.run("delete_database", {}, logs="")
