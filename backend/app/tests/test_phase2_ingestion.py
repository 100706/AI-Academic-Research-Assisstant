"""Phase 2 tests for PDF extraction, text cleaning, metadata, and document/collection APIs."""

import fitz
from fastapi.testclient import TestClient

from app.ingestion.text_cleaner import clean_text


def _build_pdf_bytes(
    pages: list[str],
    title: str | None = None,
    author: str | None = None,
    creation_date: str | None = None,
) -> bytes:
    """Generate a real in-memory PDF using PyMuPDF for testing."""
    doc = fitz.open()
    meta: dict[str, str] = {}
    if title is not None:
        meta["title"] = title
    if author is not None:
        meta["author"] = author
    if creation_date is not None:
        meta["creationDate"] = creation_date
    if meta:
        doc.set_metadata(meta)

    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_clean_text_dehyphenates_and_normalizes() -> None:
    """clean_text joins line-break hyphens and normalizes whitespace."""
    raw = "Trans-\nformer archi-\ntectures\u00ad   scale\twell.\n\n\n\nNext paragraph."
    cleaned = clean_text(raw)
    assert cleaned == "Transformer architectures scale well.\n\nNext paragraph."


def test_upload_extracts_metadata_and_pages(client: TestClient) -> None:
    """Uploading a valid PDF extracts metadata, page count, and cleaned preview."""
    page_1 = (
        "Attention Is All You Need\n\n"
        "Abstract\n"
        "We propose a new simple network architecture based solely on attention mechanisms, "
        "dispensing with recurrence and convolutions entirely for sequence transduction tasks.\n\n"
        "1. Introduction\n"
        "Recurrent models dominate sequence modeling."
    )
    page_2 = "2. Model Architecture\nSelf-attention relates different positions of a single sequence."
    pdf_bytes = _build_pdf_bytes(
        pages=[page_1, page_2],
        title="Attention Is All You Need",
        author="Ashish Vaswani, Noam Shazeer",
        creation_date="D:20170612000000Z",
    )

    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("attention.pdf", pdf_bytes, "application/pdf"))],
    )
    assert resp.status_code == 201
    data = resp.json()
    assert len(data["documents"]) == 1
    doc = data["documents"][0]
    assert doc["filename"] == "attention.pdf"
    assert doc["title"] == "Attention Is All You Need"
    assert doc["authors"] == "Ashish Vaswani, Noam Shazeer"
    assert doc["publication_year"] == 2017
    assert "attention mechanisms" in doc["abstract"]
    assert doc["page_count"] == 2
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] >= 2

    # Preview returns cleaned text per page
    preview_resp = client.get(f"/api/documents/{doc['id']}/preview")
    assert preview_resp.status_code == 200
    preview = preview_resp.json()
    assert preview["page_count"] == 2
    assert preview["pages"][0]["page_number"] == 1
    assert "Recurrent models dominate" in preview["pages"][0]["text"]
    assert preview["pages"][1]["page_number"] == 2


def test_missing_metadata_is_not_invented(client: TestClient) -> None:
    """Fields that cannot be reliably detected remain None."""
    pdf_bytes = _build_pdf_bytes(
        pages=["Results table only\nAccuracy 91.2%\nLatency 14ms"],
        title="untitled",
        author="admin",
    )
    resp = client.post(
        "/api/documents/upload",
        files=[("files", ("notes.pdf", pdf_bytes, "application/pdf"))],
    )
    assert resp.status_code == 201
    doc = resp.json()["documents"][0]
    assert doc["authors"] is None
    assert doc["abstract"] is None
    assert doc["publication_year"] is None


def test_rejects_duplicate_invalid_and_malformed_pdfs(client: TestClient) -> None:
    """Duplicate hashes, non-PDF files, and corrupted payloads are rejected safely."""
    valid_pdf = _build_pdf_bytes(["Sample academic content for deduplication test."])

    first = client.post(
        "/api/documents/upload",
        files=[("files", ("paper_v1.pdf", valid_pdf, "application/pdf"))],
    )
    assert first.status_code == 201

    # Duplicate content with different filename
    dup = client.post(
        "/api/documents/upload",
        files=[("files", ("paper_copy.pdf", valid_pdf, "application/pdf"))],
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "conflict"

    # Non-PDF extension
    wrong_ext = client.post(
        "/api/documents/upload",
        files=[("files", ("malware.txt", b"hello", "text/plain"))],
    )
    assert wrong_ext.status_code == 400
    assert wrong_ext.json()["error"]["code"] == "validation_error"

    # Spoofed .pdf extension with malformed bytes
    corrupted = client.post(
        "/api/documents/upload",
        files=[("files", ("corrupt.pdf", b"%PDF-1.4\nnot really a pdf", "application/pdf"))],
    )
    assert corrupted.status_code == 400
    assert corrupted.json()["error"]["code"] == "validation_error"


def test_collections_and_document_deletion(client: TestClient) -> None:
    """Collections group documents, and deleting a document removes DB + disk file."""
    col_resp = client.post(
        "/api/collections",
        json={"name": "RAG Systems", "description": "Retrieval-augmented generation"},
    )
    assert col_resp.status_code == 201
    collection_id = col_resp.json()["id"]

    pdf_a = _build_pdf_bytes(["Paper A: Dense Passage Retrieval."])
    pdf_b = _build_pdf_bytes(["Paper B: Retrieval-Augmented Generation."])
    upload_resp = client.post(
        "/api/documents/upload",
        data={"collection_id": collection_id},
        files=[
            ("files", ("dpr.pdf", pdf_a, "application/pdf")),
            ("files", ("rag.pdf", pdf_b, "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 201
    docs = upload_resp.json()["documents"]
    assert len(docs) == 2

    # Filter documents by collection
    filtered = client.get(f"/api/documents?collection_id={collection_id}")
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 2

    # Collection count reflects 2 documents
    cols = client.get("/api/collections").json()
    assert cols[0]["document_count"] == 2

    # Delete one document
    doc_id = docs[0]["id"]
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 204

    get_deleted = client.get(f"/api/documents/{doc_id}")
    assert get_deleted.status_code == 404

    # Delete collection leaves remaining document intact with collection_id=None
    del_col = client.delete(f"/api/collections/{collection_id}")
    assert del_col.status_code == 204
    remaining = client.get("/api/documents").json()
    assert remaining["total"] == 1
    assert remaining["documents"][0]["collection_id"] is None
