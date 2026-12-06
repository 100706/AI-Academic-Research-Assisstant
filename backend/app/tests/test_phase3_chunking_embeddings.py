"""Phase 3 tests for recursive page-aware chunking and embedding generation."""

import math

import pytest

from app.core.exceptions import ValidationError
from app.embeddings.embedding_service import SentenceTransformerEmbeddingService
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import ExtractedPage


def test_chunk_pages_preserves_page_numbers_and_metadata() -> None:
    """Every chunk preserves its exact page number, document metadata, and sequential index."""
    pages = [
        ExtractedPage(
            page_number=1,
            raw_text=(
                "Retrieval-Augmented Generation combines parametric and non-parametric memory. "
                * 12
            ),
        ),
        ExtractedPage(page_number=2, raw_text="   \n  "),  # empty page skipped
        ExtractedPage(
            page_number=3,
            raw_text="Experimental evaluation shows strong gains on open-domain QA. " * 10,
        ),
    ]

    chunks = chunk_pages(
        document_id="doc-123",
        filename="rag_paper.pdf",
        pages=pages,
        chunk_size=200,
        chunk_overlap=40,
        title="Retrieval-Augmented Generation",
        authors="Patrick Lewis et al.",
        publication_year=2020,
        collection_id="col-1",
    )

    assert len(chunks) >= 4
    page_numbers = {c.metadata["page_number"] for c in chunks}
    assert page_numbers == {1, 3}
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= 200
        assert chunk.metadata["document_id"] == "doc-123"
        assert chunk.metadata["filename"] == "rag_paper.pdf"
        assert chunk.metadata["title"] == "Retrieval-Augmented Generation"
        assert chunk.metadata["authors"] == "Patrick Lewis et al."
        assert chunk.metadata["publication_year"] == 2020
        assert chunk.metadata["collection_id"] == "col-1"
        assert chunk.metadata["chunk_index"] == idx


def test_chunk_pages_validates_bounds() -> None:
    """Invalid chunk_size or chunk_overlap raises ValidationError."""
    pages = [ExtractedPage(page_number=1, raw_text="Some text.")]
    with pytest.raises(ValidationError):
        chunk_pages("d", "f.pdf", pages, chunk_size=50, chunk_overlap=10)
    with pytest.raises(ValidationError):
        chunk_pages("d", "f.pdf", pages, chunk_size=200, chunk_overlap=200)


def test_embedding_service_produces_normalized_vectors(monkeypatch) -> None:
    """EmbeddingService delegates batch/query encoding and returns normalized float vectors."""
    import numpy as np

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            self.model_name = model_name
            self.device = device

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, inputs, **_kwargs):
            if isinstance(inputs, str):
                vec = np.array([1.0, 2.0, 2.0, 0.0], dtype=np.float32)
                return vec / np.linalg.norm(vec)
            vecs = np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 3.0, 4.0, 0.0]],
                dtype=np.float32,
            )
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        FakeSentenceTransformer,
    )

    service = SentenceTransformerEmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    assert service.dimension == 4

    doc_vecs = service.embed_documents(["first chunk", "second chunk"])
    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 4
    assert math.isclose(math.sqrt(sum(x * x for x in doc_vecs[1])), 1.0, rel_tol=1e-5)

    q_vec = service.embed_query("what is attention?")
    assert len(q_vec) == 4
    assert math.isclose(math.sqrt(sum(x * x for x in q_vec)), 1.0, rel_tol=1e-5)
