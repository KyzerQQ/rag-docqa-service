"""Turning uploaded files into clean, overlapping text chunks."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    number: int  # 1-based; plain-text files are a single page
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    doc_name: str
    chunk_index: int
    page: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}:{self.chunk_index}"


def extract_pages(filename: str, data: bytes) -> list[Page]:
    """Return the text of a file, page by page."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"Unsupported file type '{ext or filename}'. Use PDF, TXT or MD.")

    if ext == ".pdf":
        from pypdf import PdfReader  # imported lazily: only needed for PDFs

        reader = PdfReader(io.BytesIO(data))
        pages = [Page(i + 1, normalize(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    else:
        pages = [Page(1, normalize(data.decode("utf-8", errors="replace")))]

    return [p for p in pages if p.text]


def normalize(text: str) -> str:
    """Collapse the whitespace noise that PDF extraction tends to produce."""
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=\w)", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of roughly `size` characters.

    Chunks end on a paragraph, sentence or word boundary when one is close,
    and consecutive chunks share `overlap` characters so that an answer
    spanning a boundary is still retrievable.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            # Prefer the latest natural boundary in the second half of the window.
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep, size // 2)
                if cut != -1:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        # Start the next chunk `overlap` characters back, snapped forward to a
        # word boundary so chunks never begin mid-word.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        next_start = space + 1 if space != -1 else next_start
        start = max(next_start, start + 1)
    return chunks


def chunk_document(doc_id: str, doc_name: str, pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in split_text(page.text, size, overlap):
            chunks.append(Chunk(doc_id, doc_name, len(chunks), page.number, piece))
    return chunks
