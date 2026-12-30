"""FastAPI app: upload documents, then ask questions with cited answers."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from . import __version__
from .config import Settings
from .embeddings import build_embedder
from .ingest import UnsupportedFileError
from .llm import build_llm
from .rag import RagService
from .schemas import AskRequest, AskResponse, DocumentInfo, HealthResponse, IngestResponse
from .store import VectorStore

app = FastAPI(
    title="RAG Document Q&A",
    version=__version__,
    description="Upload PDF/TXT/MD files and ask questions. Answers cite the source passages.",
)


@lru_cache
def get_service() -> RagService:
    settings = Settings()
    embedder = build_embedder(settings)
    store = VectorStore(settings.data_dir, embedder_name=embedder.name)
    return RagService(settings, embedder, build_llm(settings), store)


@app.get("/health", response_model=HealthResponse)
def health(svc: RagService = Depends(get_service)) -> HealthResponse:
    return HealthResponse(status="ok", embedder=svc.embedder.name, llm=svc.llm.name, chunks_indexed=len(svc.store))


@app.post("/documents", response_model=IngestResponse, status_code=201)
async def upload_document(file: UploadFile = File(...), svc: RagService = Depends(get_service)) -> IngestResponse:
    limit = svc.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {svc.settings.max_upload_mb} MB")
    name = file.filename or "upload.txt"
    try:
        doc_id, added = svc.ingest(name, data)
    except UnsupportedFileError as exc:
        raise HTTPException(415, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Embedding backend error: {exc}") from exc
    return IngestResponse(doc_id=doc_id, name=name, chunks_added=added, already_indexed=added == 0)


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(svc: RagService = Depends(get_service)) -> list[DocumentInfo]:
    return [DocumentInfo(**d) for d in svc.store.documents()]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, svc: RagService = Depends(get_service)) -> None:
    if svc.store.delete(doc_id) == 0:
        raise HTTPException(404, "Document not found")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, svc: RagService = Depends(get_service)) -> AskResponse:
    try:
        result = svc.ask(req.question, req.top_k, req.doc_ids)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Model backend error: {exc}") from exc
    return AskResponse(answer=result.answer, citations=[asdict(c) for c in result.citations], model=result.model)
