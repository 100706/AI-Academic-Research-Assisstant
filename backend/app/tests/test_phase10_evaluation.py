"""Phase 10 tests for RAG evaluation metrics, benchmark execution, and results persistence."""

from fastapi.testclient import TestClient


def test_evaluation_run_and_results_persistence(client: TestClient) -> None:
    """POST /api/evaluation/run executes real retrieval & scoring over sample_papers and persists run."""
    run_resp = client.post(
        "/api/evaluation/run",
        json={"top_k": 3, "use_hybrid": True, "use_mmr": True},
    )
    assert run_resp.status_code == 200
    data = run_resp.json()
    assert data["dataset_name"] == "researchmate_academic_benchmark_v1"
    metrics = data["metrics"]
    assert metrics["total_questions"] == 4
    assert 0.0 <= metrics["context_precision"] <= 1.0
    assert 0.0 <= metrics["context_recall"] <= 1.0
    assert 0.0 <= metrics["answer_relevance"] <= 1.0
    assert 0.0 <= metrics["faithfulness"] <= 1.0
    assert metrics["context_recall"] > 0.0
    assert metrics["avg_retrieval_latency_ms"] >= 0.0
    assert len(data["details"]) == 4

    list_resp = client.get("/api/evaluation/results")
    assert list_resp.status_code == 200
    runs = list_resp.json()
    assert len(runs) == 1
    assert runs[0]["id"] == data["id"]


def test_load_sample_papers_endpoint(client: TestClient) -> None:
    """POST /api/documents/samples ingests and indexes bundled sample PDFs."""
    resp = client.post("/api/documents/samples")
    assert resp.status_code == 201
    docs = resp.json()["documents"]
    assert len(docs) == 3
    assert all(d["status"] == "indexed" for d in docs)
