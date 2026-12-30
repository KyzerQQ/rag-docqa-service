import numpy as np

from app.embeddings import HashingEmbedder
from app.ingest import Chunk
from app.store import VectorStore


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=256)
    a, b = emb.embed(["warranty period", "warranty period"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0, atol=1e-5)


def test_store_ranks_relevant_chunk_first(tmp_path):
    emb = HashingEmbedder()
    chunks = [
        Chunk("d1", "a.txt", 0, 1, "The warranty lasts ten years."),
        Chunk("d1", "a.txt", 1, 1, "Clean the heat sink every six months."),
        Chunk("d2", "b.txt", 0, 1, "Error E07 means overtemperature."),
    ]
    store = VectorStore(str(tmp_path), emb.name)
    store.add(chunks, emb.embed([c.text for c in chunks]))
    hits = store.search(emb.embed(["how many years is the warranty"])[0], k=2)
    assert hits[0][0].chunk_index == 0 and hits[0][0].doc_id == "d1"


def test_store_filters_by_document_and_persists(tmp_path):
    emb = HashingEmbedder()
    chunks = [Chunk("d1", "a.txt", 0, 1, "alpha beta"), Chunk("d2", "b.txt", 0, 1, "alpha gamma")]
    store = VectorStore(str(tmp_path), emb.name)
    store.add(chunks, emb.embed([c.text for c in chunks]))

    reloaded = VectorStore(str(tmp_path), emb.name)
    assert len(reloaded) == 2
    hits = reloaded.search(emb.embed(["alpha"])[0], k=5, doc_ids=["d2"])
    assert [h[0].doc_id for h in hits] == ["d2"]

    assert reloaded.delete("d1") == 1
    assert len(VectorStore(str(tmp_path), emb.name)) == 1


def test_store_refuses_index_from_other_embedder(tmp_path):
    emb = HashingEmbedder()
    store = VectorStore(str(tmp_path), emb.name)
    store.add([Chunk("d1", "a", 0, 1, "x")], emb.embed(["x"]))
    try:
        VectorStore(str(tmp_path), "ollama:nomic-embed-text")
    except RuntimeError as exc:
        assert "built with" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
