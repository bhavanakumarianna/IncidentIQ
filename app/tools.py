"""
tools.py - The 3 tools Claude can call, and their definitions.

Tool calling works like this:
- We describe each tool to Claude (name, description, JSON input schema).
- Claude decides when to call a tool and with what input.
- OUR code runs the tool and sends the result back to Claude.

Claude never runs code itself; it only asks us to run these functions.

Tools:
1. search_similar_incidents - RAG search over past incidents (FAISS).
2. analyze_logs             - Deterministic parsing of the submitted logs.
3. suggest_runbook          - Returns the standard runbook for a category.
"""

import json
import re
from collections import Counter
from pathlib import Path

from app.vector_store import IncidentVectorStore

MAX_LINE_CHARS = 300  # Keep example lines short so tool results stay small.


# ---------------------------------------------------------------------------
# Tool definitions (what Claude sees)
# ---------------------------------------------------------------------------


def build_tool_definitions(runbook_categories: list[str]) -> list[dict]:
    """Return the tool schemas sent to Claude.

    "strict": True makes the API guarantee Claude's tool input matches the
    schema exactly. Strict schemas need "additionalProperties": False and
    every property listed in "required".
    """
    return [
        {
            "name": "search_similar_incidents",
            "description": (
                "Search the database of resolved past incidents for ones similar "
                "to the current incident, using semantic (embedding) search. "
                "Returns each match's title, service, category, root cause, fix "
                "steps, and a similarity score from 0 to 1 (higher is more "
                "similar). Use a query that describes the symptoms and key error "
                "messages. Call this before deciding on a root cause."
            ),
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Symptoms and key error messages to search for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "How many similar incidents to return (1-5).",
                    },
                },
                "required": ["query", "top_k"],
                "additionalProperties": False,
            },
        },
        {
            "name": "analyze_logs",
            "description": (
                "Parse the logs submitted with this incident. Returns counts per "
                "log level, the most frequent error messages, known failure "
                "signals detected (e.g. out_of_memory, timeout, http_429), the "
                "time range, and lines matching any extra keywords you pass. "
                "The tool already has the logs; you only choose keywords. Call "
                "this first to get structured evidence."
            ),
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Extra case-insensitive terms to find in the logs. "
                            "Pass an empty list if none."
                        ),
                    },
                },
                "required": ["keywords"],
                "additionalProperties": False,
            },
        },
        {
            "name": "suggest_runbook",
            "description": (
                "Get the team's standard runbook (ordered remediation steps) for "
                "an incident category. Call this once you know the most likely "
                "category, and adapt its steps to the specific incident."
            ),
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": runbook_categories,
                        "description": "The incident category.",
                    },
                },
                "required": ["category"],
                "additionalProperties": False,
            },
        },
    ]


# ---------------------------------------------------------------------------
# Tool 2: analyze_logs (pure function, easy to test)
# ---------------------------------------------------------------------------

# Matches log levels like "ERROR" or "WARN" as whole words.
LEVEL_RE = re.compile(r"\b(PANIC|FATAL|CRITICAL|ERROR|WARNING|WARN|INFO|DEBUG)\b")

# Matches ISO-like timestamps such as 2026-11-30T10:15:02Z or 2026-11-30 10:15:02.
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")

# Common failure signals. Each name maps to a regex searched in every line.
SIGNAL_PATTERNS: dict[str, re.Pattern] = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in {
        "out_of_memory": r"OutOfMemory|OOMKilled|exit code 137|heap space|memory limit",
        "disk_full": r"no space left on device|disk (usage|full)",
        "connection_pool": r"connection pool|QueuePool|HikariPool|connection is not available|too many connections",
        "timeout": r"timed? ?out|timeout|deadline exceeded",
        "connection_refused": r"connection refused|ECONNREFUSED",
        "dns_failure": r"no such host|Name or service not known|EAI_AGAIN|NXDOMAIN|getaddrinfo",
        "tls_certificate": r"certificate (has )?expired|CERTIFICATE_VERIFY_FAILED|x509|SSL",
        "http_429": r"\b429\b|too many requests|rate limit|quota exceeded",
        "http_5xx": r"\b(500|502|503|504)\b",
        "crash_loop": r"CrashLoopBackOff|Back-off restarting",
        "missing_config": r"KeyError|environment variable|not set|missing config",
        "consumer_lag": r"consumer lag|\blag[= ]|rebalance|max\.poll\.interval",
        "cache_eviction": r"evict|cache miss|maxmemory",
        "slow_query": r"slow query|statement timeout|duration: \d+",
    }.items()
}


def _shorten(line: str) -> str:
    """Trim very long lines so results stay readable."""
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + "..."


def _normalize_message(line: str) -> str:
    """Remove variable parts (timestamps, numbers, ids) so repeats group together."""
    line = TIMESTAMP_RE.sub("", line)
    line = re.sub(r"\b[0-9a-f]{8,}\b", "<id>", line, flags=re.IGNORECASE)
    line = re.sub(r"\d+", "<n>", line)
    return line.strip()


def analyze_logs(logs: str, keywords: list[str]) -> dict:
    """Turn raw logs into structured facts Claude can cite as evidence."""
    lines = [line.rstrip() for line in logs.splitlines() if line.strip()]

    # 1. Count log levels (WARNING is counted as WARN).
    level_counts: Counter = Counter()
    for line in lines:
        match = LEVEL_RE.search(line)
        if match:
            level = match.group(1)
            level_counts["WARN" if level == "WARNING" else level] += 1

    # 2. Group error lines by their normalized message to find the top errors.
    error_lines = [
        line
        for line in lines
        if re.search(r"\b(PANIC|FATAL|CRITICAL|ERROR)\b|Exception|Traceback", line)
    ]
    grouped: dict[str, list[str]] = {}
    for line in error_lines:
        grouped.setdefault(_normalize_message(line), []).append(line)
    top_errors = sorted(grouped.values(), key=len, reverse=True)[:5]

    # 3. Detect known failure signals.
    signals = {}
    for name, pattern in SIGNAL_PATTERNS.items():
        hits = [line for line in lines if pattern.search(line)]
        if hits:
            signals[name] = {"count": len(hits), "example": _shorten(hits[0])}

    # 4. Find lines matching the extra keywords Claude asked for.
    keyword_matches = {}
    for keyword in keywords:
        hits = [line for line in lines if keyword.lower() in line.lower()]
        keyword_matches[keyword] = {
            "count": len(hits),
            "examples": [_shorten(h) for h in hits[:3]],
        }

    # 5. Time range covered by the logs (if they have timestamps).
    timestamps = [m.group(0) for line in lines if (m := TIMESTAMP_RE.search(line))]

    return {
        "total_lines": len(lines),
        "level_counts": dict(level_counts),
        "first_error": _shorten(error_lines[0]) if error_lines else None,
        "top_errors": [
            {"count": len(group), "example": _shorten(group[0])} for group in top_errors
        ],
        "signals": signals,
        "keyword_matches": keyword_matches,
        "time_range": {"start": timestamps[0], "end": timestamps[-1]}
        if timestamps
        else None,
    }


# ---------------------------------------------------------------------------
# Toolbox: runs whichever tool Claude asks for
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """Raised when a tool call can't be completed (sent back to Claude as an error)."""


def load_runbooks(path: Path) -> dict[str, dict]:
    """Read runbooks.json into a {category: runbook} dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["runbooks"]


class IncidentToolbox:
    """Holds the shared resources the tools need and dispatches tool calls."""

    def __init__(self, store: IncidentVectorStore, runbooks: dict[str, dict]):
        self.store = store
        self.runbooks = runbooks
        self.definitions = build_tool_definitions(sorted(runbooks))

    def run(self, name: str, tool_input: dict, logs: str) -> dict:
        """Run one tool. `logs` is the current incident's logs (for analyze_logs)."""
        if name == "search_similar_incidents":
            top_k = max(1, min(int(tool_input.get("top_k", 3)), 5))
            matches = self.store.search(tool_input["query"], top_k=top_k)
            return {"matches": matches}

        if name == "analyze_logs":
            return analyze_logs(logs, tool_input.get("keywords", []))

        if name == "suggest_runbook":
            category = tool_input["category"]
            if category not in self.runbooks:
                raise ToolError(
                    f"Unknown category '{category}'. "
                    f"Valid categories: {', '.join(sorted(self.runbooks))}"
                )
            return {"category": category, **self.runbooks[category]}

        raise ToolError(f"Unknown tool '{name}'")
