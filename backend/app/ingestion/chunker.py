"""Recursive text chunking preserving document and page-level metadata."""

from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import ValidationError
from app.ingestion.pdf_loader import ExtractedPage
from app.ingestion.text_cleaner import clean_text


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk ready for embedding and vector indexing."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_pages(
    document_id: str,
    filename: str,
    pages: list[ExtractedPage],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    title: str | None = None,
    authors: str | None = None,
    publication_year: int | None = None,
    collection_id: str | None = None,
) -> list[DocumentChunk]:
    """Split cleaned PDF pages using RecursiveCharacterTextSplitter.

    Chunks are created per page so every chunk retains an exact page_number.
    """
    if chunk_size < 100:
        raise ValidationError("chunk_size must be at least 100.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValidationError("chunk_overlap must be >= 0 and < chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks: list[DocumentChunk] = []
    global_idx = 0

    for page in pages:
        cleaned = clean_text(page.raw_text)
        if not cleaned:
            continue

        pieces = splitter.split_text(cleaned)
        for piece in pieces:
            stripped = piece.strip()
            if not stripped:
                continue

            metadata: dict[str, Any] = {
                "document_id": document_id,
                "filename": filename,
                "page_number": page.page_number,
                "chunk_index": global_idx,
            }
            if title:
                metadata["title"] = title
            if authors:
                metadata["authors"] = authors
            if publication_year is not None:
                metadata["publication_year"] = publication_year
            if collection_id:
                metadata["collection_id"] = collection_id

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}::p{page.page_number}::c{global_idx}",
                    text=stripped,
                    metadata=metadata,
                )
            )
            global_idx += 1

    return chunks
