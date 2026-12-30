"""A small in-memory vector store with JSON + .npy persistence.

Brute-force cosine similarity is exact and fast up to tens of thousands of
chunks, which is the scale this service targets. The interface is narrow on
purpose, so it can be swapped for pgvector, Qdrant or FAISS later.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .ingest import Chunk


class VectorStore:
    def __init__(self, data_dir: str | None = None, embedder_name: str = ""):
        self._lock = threading.Lock()
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._dir = Path(data_dir) if data_dir else None
        self.embedder_name = embedder_name
        if self._dir:
            self._load()

    # ---- queries -------------------------------------------------------
    def __len__(self) -> int:
        return len(self._chunks)

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self._chunks:
            entry = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "name": c.doc_name, "chunks": 0, "pages": set()})
            entry["chunks"] += 1
            entry["pages"].add(c.page)
        return [{**d, "pages": len(d["pages"])} for d in docs.values()]

    def search(self, query_vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        with self._lock:
            if self._vectors is None or not self._chunks:
                return []
            scores = self._vectors @ query_vector.astype(np.float32)
            if doc_ids:
                allowed = np.array([c.doc_id in doc_ids for c in self._chunks])
                scores = np.where(allowed, scores, -np.inf)
            order = np.argsort(-scores)[:k]
            return [(self._chunks[i], float(scores[i])) for i in order if np.isfinite(scores[i])]

    # ---- mutations -----------------------------------------------------
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        with self._lock:
            self._chunks.extend(chunks)
            self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])
            self._save()

    def delete(self, doc_id: str) -> int:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            removed = len(self._chunks) - len(keep)
            if removed:
                self._chunks = [self._chunks[i] for i in keep]
                self._vectors = self._vectors[keep] if keep and self._vectors is not None else None
                self._save()
            return removed

    # ---- persistence ---------------------------------------------------
    def _save(self) -> None:
        if not self._dir:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        meta = {"embedder": self.embedder_name, "chunks": [asdict(c) for c in self._chunks]}
        (self._dir / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        if self._vectors is not None:
            np.save(self._dir / "vectors.npy", self._vectors)
        else:
            (self._dir / "vectors.npy").unlink(missing_ok=True)

    def _load(self) -> None:
        meta_path, vec_path = self._dir / "chunks.json", self._dir / "vectors.npy"
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("embedder") and self.embedder_name and meta["embedder"] != self.embedder_name:
            raise RuntimeError(
                f"Index in {self._dir} was built with '{meta['embedder']}', but the current embedder is "
                f"'{self.embedder_name}'. Delete the data directory or switch EMBED_BACKEND back."
            )
        self._chunks = [Chunk(**c) for c in meta["chunks"]]
        self._vectors = np.load(vec_path) if vec_path.exists() else None
