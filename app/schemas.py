from __future__ import annotations

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    name: str
    chunks_added: int
    already_indexed: bool


class DocumentInfo(BaseModel):
    doc_id: str
    name: str
    chunks: int
    pages: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None


class CitationOut(BaseModel):
    number: int
    doc_id: str
    doc_name: str
    page: int
    chunk_id: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    model: str


class HealthResponse(BaseModel):
    status: str
    embedder: str
    llm: str
    chunks_indexed: int
