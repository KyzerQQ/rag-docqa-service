import pytest

from app.ingest import UnsupportedFileError, extract_pages, normalize, split_text
from tests.conftest import make_pdf


def test_split_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share text
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_split_prefers_sentence_boundaries():
    text = ("This is a sentence about inverters. " * 20).strip()
    for chunk in split_text(text, size=120, overlap=20)[:-1]:
        assert chunk.endswith(".")


def test_split_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_text("abc", size=10, overlap=10)


def test_normalize_joins_hyphenated_words_and_spaces():
    assert normalize("inver-\nter   output\n\n\n\nnext") == "inverter output\n\nnext"


def test_extract_pdf_pages():
    pdf = make_pdf(["First page about warranty.", "Second page about errors."])
    pages = extract_pages("manual.pdf", pdf)
    assert [p.number for p in pages] == [1, 2]
    assert "warranty" in pages[0].text
    assert "errors" in pages[1].text


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileError):
        extract_pages("image.png", b"\x89PNG")
