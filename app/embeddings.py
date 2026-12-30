"""Embedding backends behind one small interface.

* HashingEmbedder  - deterministic, dependency-free, good enough for keyword
                     style retrieval. Used by default and in tests.
* OllamaEmbedder   - local embedding model through Ollama (e.g. nomic-embed-text).
* OpenAIEmbedder   - any OpenAI-compatible /embeddings endpoint.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx
import numpy as np

from .config import Settings

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Small English stopword list. Removing these keeps short questions
# ("what does X mean?") from matching on filler words.
STOPWORDS = frozenset(
    """a an the is are was were be been of to in on for and or not what which who whom how when where why
    does do did it its this that these those with by as at from can could i you me my your we our they
    there here about into than then so if but any all""".split()
)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def content_terms(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


class HashingEmbedder:
    """Feature hashing over word unigrams and bigrams with sublinear TF."""

    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _index(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = content_terms(text)
            counts: dict[str, int] = {}
            for feat in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
                counts[feat] = counts.get(feat, 0) + 1
            for feat, count in counts.items():
                idx, sign = self._index(feat)
                out[row, idx] += sign * (1.0 + math.log(count))
        return _normalize_rows(out)


class OllamaEmbedder:
    def __init__(self, settings: Settings):
        self.url = settings.ollama_url.rstrip("/") + "/api/embed"
        self.model = settings.ollama_embed_model
        self.timeout = settings.request_timeout_s
        self.name = f"ollama:{self.model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = httpx.post(self.url, json={"model": self.model, "input": texts}, timeout=self.timeout)
        resp.raise_for_status()
        return _normalize_rows(np.asarray(resp.json()["embeddings"], dtype=np.float32))


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        self.url = settings.openai_base_url.rstrip("/") + "/embeddings"
        self.model = settings.openai_embed_model
        self.headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        self.timeout = settings.request_timeout_s
        self.name = f"openai:{self.model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = httpx.post(
            self.url, headers=self.headers, json={"model": self.model, "input": texts}, timeout=self.timeout
        )
        resp.raise_for_status()
        rows = sorted(resp.json()["data"], key=lambda item: item["index"])
        return _normalize_rows(np.asarray([r["embedding"] for r in rows], dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    backend = settings.embed_backend.lower()
    if backend == "hash":
        return HashingEmbedder()
    if backend == "ollama":
        return OllamaEmbedder(settings)
    if backend == "openai":
        return OpenAIEmbedder(settings)
    raise ValueError(f"Unknown EMBED_BACKEND '{settings.embed_backend}' (use hash, ollama or openai)")
