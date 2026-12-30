"""Model backends are tested against a fake HTTP layer, so no server is needed."""

import httpx
import numpy as np

from app.config import Settings
from app.embeddings import OllamaEmbedder, OpenAIEmbedder, build_embedder
from app.ingest import Chunk
from app.llm import OllamaLLM, OpenAILLM, build_llm
from app.rag import RagService
from app.store import VectorStore


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_ollama_chat_payload(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None, headers=None):
        seen.update(url=url, json=json)
        return FakeResponse({"message": {"content": " It lasts 10 years [1]. "}})

    monkeypatch.setattr(httpx, "post", fake_post)
    llm = OllamaLLM(Settings(ollama_url="http://gpu-box:11434/", ollama_chat_model="qwen2.5:7b"))
    assert llm.complete("sys", "user", [], "q") == "It lasts 10 years [1]."
    assert seen["url"] == "http://gpu-box:11434/api/chat"
    assert seen["json"]["model"] == "qwen2.5:7b"
    assert seen["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_openai_compatible_chat_sends_bearer_token(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None, headers=None):
        seen.update(url=url, headers=headers)
        return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    llm = OpenAILLM(Settings(openai_base_url="http://localhost:8000/v1", openai_api_key="test-key"))
    assert llm.complete("s", "u", [], "q") == "ok"
    assert seen["url"] == "http://localhost:8000/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key"


def test_embedders_normalise_and_keep_order(monkeypatch):
    def fake_post(url, json=None, timeout=None, headers=None):
        if url.endswith("/api/embed"):
            return FakeResponse({"embeddings": [[3.0, 4.0], [0.0, 2.0]]})
        return FakeResponse({"data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 4.0]}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    for emb in (OllamaEmbedder(Settings()), OpenAIEmbedder(Settings())):
        vecs = emb.embed(["a", "b"])
        assert np.allclose(vecs, [[0.6, 0.8], [0.0, 1.0]])


def test_only_cited_passages_are_returned():
    class CitesSecond:
        name = "fake"

        def complete(self, system, user, contexts, question):
            return "The answer is in the second passage [2]."

    class FixedEmbedder:
        name = "fixed"

        def embed(self, texts):
            return np.ones((len(texts), 2), dtype=np.float32) / np.sqrt(2)

    store = VectorStore(None, "fixed")
    chunks = [Chunk("d", "doc.txt", i, 1, f"passage {i}") for i in range(3)]
    store.add(chunks, FixedEmbedder().embed(["x"] * 3))
    svc = RagService(Settings(top_k=3), FixedEmbedder(), CitesSecond(), store)
    answer = svc.ask("question?")
    assert [c.number for c in answer.citations] == [2]


def test_factories_reject_unknown_backends():
    for factory, field in ((build_llm, "llm_backend"), (build_embedder, "embed_backend")):
        try:
            factory(Settings(**{field: "nope"}))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{factory.__name__} accepted an unknown backend")
