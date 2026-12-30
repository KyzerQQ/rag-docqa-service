# RAG Document Q&A Service

![tests](https://github.com/KyzerQQ/rag-docqa-service/actions/workflows/ci.yml/badge.svg)

A small, production-shaped **retrieval-augmented generation (RAG)** API. Upload PDF, TXT or Markdown files, ask questions in plain language, and get answers that **cite the exact passages** they came from.

It runs fully **locally with [Ollama](https://ollama.com)** (tested target: a single 12 GB consumer GPU), can switch to any **OpenAI-compatible** server with one environment variable, and also has a **zero-dependency mode** so it starts and passes its tests on any laptop without a model.

## Features

- `POST /documents` upload, text extraction (PDF page numbers kept), chunking with overlap
- Pluggable embeddings: built-in hashing embedder, Ollama (`nomic-embed-text`), or OpenAI-compatible
- Pluggable answer generation: Ollama chat model, OpenAI-compatible, or a model-free extractive fallback
- Answers cite passages as `[1]`, `[2]`; the API returns only the passages the answer actually cites, with document name, page and score
- Says "I could not find the answer" instead of guessing when retrieval finds nothing relevant
- Retrieved text is fenced and labelled as untrusted in the prompt, as a first defence against **indirect prompt injection** hidden in documents
- Duplicate uploads are detected by content hash; index persists to disk and refuses to load if the embedding model changed
- 24 tests, no network needed; GitHub Actions CI

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /documents| I[Ingest<br/>extract + chunk]
    I --> E[Embedder<br/>hash / Ollama / OpenAI]
    E --> S[(Vector store<br/>numpy + JSON)]
    U -->|POST /ask| R[Retriever<br/>top-k cosine]
    S --> R
    R --> P[Prompt builder<br/>numbered, fenced passages]
    P --> L[LLM<br/>Ollama / OpenAI / extractive]
    L --> C[Citation filter]
    C -->|answer + sources| U
```

| Module | Responsibility |
| --- | --- |
| `app/ingest.py` | PDF/TXT/MD text extraction, cleanup, boundary-aware chunking |
| `app/embeddings.py` | `Embedder` protocol and three implementations |
| `app/store.py` | Thread-safe in-memory vector store with disk persistence |
| `app/llm.py` | `LLM` protocol and three implementations |
| `app/rag.py` | The pipeline: ingest, retrieve, prompt, answer, citations |
| `app/main.py` | FastAPI routes and error mapping |

The vector store is a brute-force cosine search on a numpy matrix. That is exact and fast up to tens of thousands of chunks, and its interface is narrow enough to swap for pgvector, Qdrant or FAISS when a project outgrows it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q                                            # 24 passed
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API, or use curl:

```bash
curl -F "file=@samples/helios-inverter-manual.md" localhost:8000/documents
curl localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "How long is the warranty and can it be extended?"}'
```

Sample output (default model-free mode):

```json
{
  "answer": "The standard warranty is 10 years from the date of purchase. [1] It can be extended to 15 years by registering the product in the Helios app within 90 days of installation. [1]",
  "citations": [
    {
      "number": 1,
      "doc_name": "helios-inverter-manual.md",
      "page": 1,
      "chunk_id": "835cdbb5e6c1:2",
      "score": 0.1092,
      "snippet": "... ## 6. Warranty ..."
    }
  ],
  "model": "extractive"
}
```

## Running with local models (Ollama)

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
export EMBED_BACKEND=ollama LLM_BACKEND=ollama
uvicorn app.main:app
```

Or run the API and Ollama together with Docker:

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.1:8b
docker compose exec ollama ollama pull nomic-embed-text
```

To use OpenAI or any compatible server (vLLM, LM Studio, llama.cpp server), set `EMBED_BACKEND=openai`, `LLM_BACKEND=openai`, `OPENAI_BASE_URL` and `OPENAI_API_KEY`. All settings are listed in [`.env.example`](.env.example).

> Changing the embedding backend changes the vector space, so delete the `data/` folder and re-upload your documents afterwards. The service refuses to load a mismatched index rather than returning wrong results.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Status, active backends, number of indexed chunks |
| `POST` | `/documents` | Upload a file (multipart field `file`) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{doc_id}` | Remove a document and its chunks |
| `POST` | `/ask` | `{"question": "...", "top_k": 4, "doc_ids": ["..."]}` |

## Design decisions

- **Protocols over frameworks.** Embedders and LLMs are tiny classes behind a `Protocol`, not LangChain wrappers. Every backend is about 20 lines, easy to read and easy to test with a fake HTTP layer.
- **Citations are verified, not trusted.** The service parses `[n]` markers in the model output and returns only those passages, so the user can check every claim. If a model cites nothing, all retrieved passages are returned instead of none.
- **Fail closed.** No relevant passages above `MIN_SCORE` means a fixed "not found" answer, and the model is never called with empty context.
- **Defence against indirect prompt injection.** Document text is placed between `<<<` and `>>>` fences and the system prompt tells the model to treat it as data. This lowers the risk but does not remove it; see my [prompt-injection-scanner](https://github.com/KyzerQQ/prompt-injection-scanner) for a complementary check.

## Limitations and next steps

- Scanned PDFs need OCR, which is not included.
- The hashing embedder matches words, not meaning. Use a real embedding model for semantic search.
- Next: hybrid search (BM25 + vectors), a re-ranker, streaming answers, and an evaluation set with answer-faithfulness scoring.

## License

MIT
