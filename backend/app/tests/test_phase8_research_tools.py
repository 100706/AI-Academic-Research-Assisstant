"""Phase 8 tests for structured summarization and multi-paper comparison."""

import json

import fitz
from fastapi.testclient import TestClient

from app.tests.conftest import RecordingTestLLMProvider


def _make_pdf(pages: list[str], title: str | None = None) -> bytes:
    doc = fitz.open()
    if title:
        doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_structured_paper_summarization(
    client: TestClient,
    llm_provider: RecordingTestLLMProvider,
) -> None:
    """POST /api/research/summarize returns all 8 structured fields and source citations."""
    pdf_bytes = _make_pdf(
        [
            "Introduction: Neural retrievers struggle on out-of-domain queries.",
            "Methodology: We train a late-interaction ColBERT encoder on MS MARCO.",
            "Results: ColBERT achieves 36.0 MRR@10 on MS MARCO dev. Limitations include index size.",
        ],
        title="ColBERT: Efficient and Effective Passage Search",
    )
    up = client.post(
        "/api/documents/upload",
        files=[("files", ("colbert.pdf", pdf_bytes, "application/pdf"))],
    )
    assert up.status_code == 201
    doc_id = up.json()["documents"][0]["id"]

    llm_provider.next_response = json.dumps(
        {
            "research_problem": "Dense retrievers suffer from high latency or lossy compression [Page: 1].",
            "research_objectives": "Enable scalable late-interaction retrieval [Page: 2].",
            "proposed_methodology": "Token-level MaxSim late interaction over BERT representations [Page: 2].",
            "dataset_used": "MS MARCO [Page: 2].",
            "key_findings": "Late interaction preserves fine-grained matching [Page: 3].",
            "results": "36.0 MRR@10 on MS MARCO dev [Page: 3].",
            "limitations": "Large token-level index memory footprint [Page: 3].",
            "future_scope": "Vector quantization to shrink index storage.",
        }
    )

    resp = client.post("/api/research/summarize", json={"document_id": doc_id})
    assert resp.status_code == 200
    data = resp.json()
    assert data["document_id"] == doc_id
    assert data["summary"]["dataset_used"] == "MS MARCO [Page: 2]."
    assert "36.0 MRR@10" in data["summary"]["results"]
    assert len(data["citations"]) >= 1


def test_multi_paper_comparison_distinguishes_facts_and_interpretation(
    client: TestClient,
    llm_provider: RecordingTestLLMProvider,
) -> None:
    """POST /api/research/compare returns a structured table separating stated facts from AI synthesis."""
    pdf_1 = _make_pdf(
        ["BM25 uses exact term matching on inverted indexes with low memory usage."],
        title="BM25 Probabilistic Retrieval",
    )
    pdf_2 = _make_pdf(
        ["DPR uses dual BERT encoders for dense vector retrieval on Natural Questions."],
        title="Dense Passage Retrieval",
    )

    up = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("bm25.pdf", pdf_1, "application/pdf")),
            ("files", ("dpr.pdf", pdf_2, "application/pdf")),
        ],
    )
    assert up.status_code == 201
    doc1_id = up.json()["documents"][0]["id"]
    doc2_id = up.json()["documents"][1]["id"]

    llm_provider.next_response = json.dumps(
        {
            "rows": [
                {
                    "dimension": "Methodologies",
                    "cells": [
                        {
                            "document_id": doc1_id,
                            "stated_in_paper": "Exact lexical scoring on inverted index [Page: 1].",
                            "page_references": [1],
                        },
                        {
                            "document_id": doc2_id,
                            "stated_in_paper": "Dual BERT dense bi-encoder [Page: 1].",
                            "page_references": [1],
                        },
                    ],
                    "ai_interpretation": "BM25 excels at exact terminology whereas DPR captures semantic paraphrases.",
                }
            ],
            "overall_ai_interpretation": "Combining BM25 and DPR via hybrid search balances precision and semantic recall.",
        }
    )

    resp = client.post(
        "/api/research/compare",
        json={"document_ids": [doc1_id, doc2_id]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["papers"]) == 2
    assert len(data["table"]) == 8
    method_row = next(r for r in data["table"] if r["dimension"] == "Methodologies")
    assert len(method_row["cells"]) == 2
    assert "inverted index" in method_row["cells"][0]["stated_in_paper"]
    assert "BM25 excels" in method_row["ai_interpretation"]
    assert "hybrid search" in data["overall_ai_interpretation"]
