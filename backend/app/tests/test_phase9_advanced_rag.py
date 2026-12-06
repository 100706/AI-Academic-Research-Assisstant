"""Phase 9 tests for hybrid BM25+vector retrieval, MMR, query transformation, reranking, and compression."""

import fitz
from fastapi.testclient import TestClient

from app.retrieval.reranker import CrossEncoderReranker, compress_chunks
from app.retrieval.retriever import BM25Scorer, mmr_select, reciprocal_rank_fusion
from app.vectorstore.chroma_service import RetrievedChunk


def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_bm25_hybrid_and_rrf() -> None:
    """BM25 ranks exact lexical matches and RRF fuses multiple ranked lists."""
    chunks = [
        RetrievedChunk("c1", "Reciprocal rank fusion merges lexical BM25 and dense retrieval.", 0.6, {}),
        RetrievedChunk("c2", "Quantum entanglement experiments in photonic cavities.", 0.8, {}),
        RetrievedChunk("c3", "Dense vector retrieval using cosine similarity in ChromaDB.", 0.7, {}),
    ]
    bm25 = BM25Scorer(chunks)
    lex_hits = bm25.search("BM25 lexical rank fusion", top_k=2)
    assert len(lex_hits) == 1
    assert lex_hits[0].chunk_id == "c1"

    fused = reciprocal_rank_fusion([[chunks[2], chunks[0]], lex_hits], top_k=2)
    assert fused[0].chunk_id == "c1"


def test_mmr_balances_relevance_and_diversity() -> None:
    """MMR avoids near-duplicate passages in favor of diverse relevant ones."""
    c_dup1 = RetrievedChunk("d1", "Attention mechanism uses queries and keys.", 0.95, {})
    c_dup2 = RetrievedChunk("d2", "Attention mechanism uses queries and keys.", 0.94, {})
    c_div = RetrievedChunk("d3", "Positional encoding adds sequence order.", 0.85, {})

    q_emb = [0.8, 0.6]
    cand_embs = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]

    selected = mmr_select(
        query_embedding=q_emb,
        candidates=[c_dup1, c_dup2, c_div],
        candidate_embeddings=cand_embs,
        top_k=2,
        lambda_mult=0.5,
    )
    assert {c.chunk_id for c in selected} == {"d1", "d3"}


def test_reranker_fallback_and_context_compression() -> None:
    """CrossEncoderReranker fallback and sentence-level context compression work deterministically."""
    reranker = CrossEncoderReranker(model_name="nonexistent/offline-model")
    reranker._load_failed = True  # simulate offline environment

    chunks = [
        RetrievedChunk("a", "Unrelated filler text about weather patterns.", 0.8, {}),
        RetrievedChunk(
            "b",
            "First introductory sentence. Second sentence discusses transformer attention heads. "
            "Third sentence discusses dataset splits. Fourth boilerplate acknowledgement sentence.",
            0.75,
            {},
        ),
    ]
    reranked = reranker.rerank("transformer attention heads", chunks, top_k=2)
    assert reranked[0].chunk_id == "b"

    compressed = compress_chunks(
        "transformer attention heads",
        [
            RetrievedChunk(
                "b",
                "Introductory framing sentence here. " * 5
                + "Transformer attention heads learn parallel subspace projections. "
                + "Acknowledgements and funding disclosures appear at the end. " * 3,
                0.9,
                {},
            )
        ],
        max_sentences_per_chunk=2,
        min_chunk_chars=100,
    )
    assert "Transformer attention heads" in compressed[0].text
    assert len(compressed[0].text) < 400


def test_chat_endpoint_with_all_advanced_rag_flags(client: TestClient) -> None:
    """POST /api/chat executes rewrite, multi-query, hybrid, MMR, rerank, and compression end-to-end."""
    pdf_a = _make_pdf(
        [
            "RAG combines dense retrieval with BM25 lexical search for higher recall. "
            "Cross-encoder reranking scores query-passage pairs jointly for precision. "
            "Acknowledgements: supported by university compute grant."
        ]
    )
    pdf_b = _make_pdf(["Maximal Marginal Relevance reduces redundancy in top-k retrieved chunks."])

    up = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("rag_hybrid.pdf", pdf_a, "application/pdf")),
            ("files", ("mmr.pdf", pdf_b, "application/pdf")),
        ],
    )
    assert up.status_code == 201

    resp = client.post(
        "/api/chat",
        json={
            "message": "How does RAG improve recall?",
            "retrieval": {
                "top_k": 2,
                "use_query_rewrite": True,
                "use_multi_query": True,
                "use_hybrid": True,
                "use_mmr": True,
                "use_reranker": True,
                "use_context_compression": True,
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    steps = data["retrieval_metadata"]["applied_steps"]
    assert "query_rewrite" in steps
    assert "multi_query" in steps
    assert "hybrid_bm25" in steps
    assert "cross_encoder_rerank" in steps
    assert "context_compression" in steps
