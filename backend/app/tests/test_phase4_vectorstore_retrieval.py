"""Phase 4 tests for ChromaDB persistence, re-indexing, deletion sync, and semantic retrieval."""

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.retrieval.retriever import SemanticRetriever
from app.tests.conftest import DeterministicTestEmbeddingProvider
from app.vectorstore.chroma_service import ChromaVectorStore


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(54, 54, 540, 750), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_upload_indexes_to_chroma_and_retrieves_semantically(
    client: TestClient,
    test_settings: Settings,
    embedding_provider: DeterministicTestEmbeddingProvider,
) -> None:
    """Uploaded papers are persisted in ChromaDB and retrieved with accurate page metadata."""
    pdf_transformers = _make_pdf(
        [
            "Transformer models use multi-head self-attention to capture global dependencies.",
            "Positional encodings inject token order information into embeddings.",
        ]
    )
    pdf_biology = _make_pdf(
        [
            "CRISPR-Cas9 enables targeted genome editing using guide RNA sequences.",
        ]
    )

    resp = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("transformers.pdf", pdf_transformers, "application/pdf")),
            ("files", ("crispr.pdf", pdf_biology, "application/pdf")),
        ],
    )
    assert resp.status_code == 201
    docs = resp.json()["documents"]
    transformer_id = docs[0]["id"]
    crispr_id = docs[1]["id"]

    # Re-open persistent ChromaDB from disk to verify persistence
    store = ChromaVectorStore(
        persist_directory=Path(test_settings.chroma_persist_dir).resolve(),
        collection_name=test_settings.chroma_collection_name,
    )
    assert store.count() >= 3

    retriever = SemanticRetriever(embedding_service=embedding_provider, vector_store=store)
    hits = retriever.retrieve("multi-head self-attention dependencies", top_k=2)
    assert len(hits) >= 1
    assert hits[0].metadata["document_id"] == transformer_id
    assert hits[0].metadata["filename"] == "transformers.pdf"
    assert hits[0].metadata["page_number"] == 1

    # Metadata filter restricts search strictly to the specified document
    filtered_hits = retriever.retrieve(
        "multi-head self-attention",
        top_k=5,
        document_ids=[crispr_id],
    )
    assert all(h.metadata["document_id"] == crispr_id for h in filtered_hits)


def test_reindex_and_delete_sync_vectorstore(
    client: TestClient,
    test_settings: Settings,
) -> None:
    """Re-indexing updates chunk counts cleanly and deleting removes vectors."""
    long_text = "Neural information retrieval improves passage ranking. " * 25
    pdf_bytes = _make_pdf([long_text])

    upload = client.post(
        "/api/documents/upload",
        data={"auto_index": "false"},
        files=[("files", ("ir.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload.status_code == 201
    doc = upload.json()["documents"][0]
    assert doc["status"] == "extracted"
    assert doc["chunk_count"] == 0

    reindex = client.post(
        f"/api/documents/{doc['id']}/reindex",
        json={"chunk_size": 250, "chunk_overlap": 50},
    )
    assert reindex.status_code == 200
    reindexed_doc = reindex.json()
    assert reindexed_doc["status"] == "indexed"
    assert reindexed_doc["chunk_count"] >= 4

    store = ChromaVectorStore(
        persist_directory=Path(test_settings.chroma_persist_dir).resolve(),
        collection_name=test_settings.chroma_collection_name,
    )
    assert store.count() == reindexed_doc["chunk_count"]

    del_resp = client.delete(f"/api/documents/{doc['id']}")
    assert del_resp.status_code == 204
    assert store.count() == 0
