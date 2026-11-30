"""
conftest.py - Shared test helpers (pytest loads this automatically).

Tests must run offline, fast, and for free, so we replace two things:
- The embedding model -> FakeEmbedder (simple word hashing, no download).
- The Claude API      -> FakeClaudeClient (returns pre-scripted replies).

Everything else (FAISS, tools, agent loop, FastAPI) is the real code.
"""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.tools import IncidentToolbox, load_runbooks
from app.vector_store import IncidentVectorStore, load_incidents

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class FakeEmbedder:
    """Bag-of-words embedder: texts sharing words get similar vectors."""

    dim = 256

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                vectors[row, bucket] += 1.0
        return vectors


# --- Helpers to build fake Claude response objects -------------------------


def tool_use(block_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def reply(stop_reason: str, *blocks) -> SimpleNamespace:
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


def final_answer(**overrides) -> SimpleNamespace:
    """A valid final JSON answer from Claude."""
    answer = {
        "root_cause": "Connection pool exhausted",
        "evidence": ["HikariPool-1 - Connection is not available"],
        "fix_steps": ["Raise pool size", "Find slow queries"],
        "similar_incidents": ["INC-001"],
    }
    answer.update(overrides)
    return reply("end_turn", text(json.dumps(answer)))


class FakeClaudeClient:
    """Mimics client.beta.messages.create(), returning scripted replies in order."""

    def __init__(self, replies: list):
        self._replies = list(replies)
        self.calls: list[dict] = []  # Every request the agent sent, for assertions.
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # Copy the message list: the agent keeps appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self._replies:
            raise AssertionError("FakeClaudeClient ran out of scripted replies")
        return self._replies.pop(0)


# --- Fixtures ---------------------------------------------------------------


@pytest.fixture(scope="session")
def store() -> IncidentVectorStore:
    return IncidentVectorStore(load_incidents(DATA_DIR / "incidents.json"), FakeEmbedder())


@pytest.fixture(scope="session")
def toolbox(store) -> IncidentToolbox:
    return IncidentToolbox(store, load_runbooks(DATA_DIR / "runbooks.json"))
