"""
vector_store.py - Retrieval for RAG, using FAISS.

How it works:
1. Each past incident is turned into text (title + summary + logs + cause).
2. An embedding model turns that text into a vector (a list of numbers).
   Texts with similar meaning get vectors that point in similar directions.
3. FAISS stores the vectors and quickly finds the closest ones to a query.

We normalize vectors and use an inner-product index, which is the same as
cosine similarity: a score of 1.0 means "same direction", 0 means unrelated.
"""

import json
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np


class Embedder(Protocol):
    """Anything with an encode() method that turns texts into vectors.

    Using a Protocol lets tests swap in a tiny fake embedder, so tests run
    fast and offline without downloading a model.
    """

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Real embedder backed by a local sentence-transformers model."""

    def __init__(self, model_name: str):
        # Imported here so the heavy library only loads when actually used.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, convert_to_numpy=True)
        return np.asarray(vectors, dtype="float32")


def load_incidents(path: Path) -> list[dict]:
    """Read the sample incident dataset from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["incidents"]


def incident_to_text(incident: dict) -> str:
    """Combine the useful fields of an incident into one searchable text."""
    return "\n".join(
        [
            incident["title"],
            f"Service: {incident['service']}",
            incident["summary"],
            incident["log_excerpt"],
            f"Root cause: {incident['root_cause']}",
        ]
    )


class IncidentVectorStore:
    """Holds past incidents and their FAISS index."""

    def __init__(self, incidents: list[dict], embedder: Embedder):
        self.incidents = incidents
        self._embedder = embedder

        # Embed every incident once, at startup.
        vectors = self._embed([incident_to_text(i) for i in incidents])

        # IndexFlatIP = exact search using inner product (cosine after normalizing).
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts and normalize to unit length (needed for cosine)."""
        vectors = np.ascontiguousarray(self._embedder.encode(texts), dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    @property
    def size(self) -> int:
        """Number of incidents in the index."""
        return self._index.ntotal

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the top_k most similar past incidents with a similarity score."""
        top_k = max(1, min(top_k, self.size))
        scores, ids = self._index.search(self._embed([query]), top_k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:  # FAISS uses -1 for "no result"
                continue
            incident = self.incidents[idx]
            results.append({**incident, "similarity": round(float(score), 3)})
        return results
