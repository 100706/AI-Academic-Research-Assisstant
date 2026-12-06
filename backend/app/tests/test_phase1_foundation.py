"""Phase 1 tests covering configuration, SQLite schema, health, and error handling."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.database.db import get_session_factory
from app.database.models import Collection, Document, DocumentStatus


def test_settings_reject_invalid_chunk_overlap() -> None:
    """chunk_overlap must remain strictly smaller than chunk_size."""
    with pytest.raises(PydanticValidationError):
        Settings(chunk_size=500, chunk_overlap=500)


def test_health_endpoint(client: TestClient) -> None:
    """GET /api/health confirms app liveness and database connectivity."""
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "ResearchMate"
    assert payload["database"] == "ok"


def test_system_info_reports_gemini_status_without_leaking_key(client: TestClient) -> None:
    """GET /api/system/info reports counts and sanitized Gemini readiness."""
    response = client.get("/api/system/info")
    assert response.status_code == 200
    payload = response.json()
    assert payload["database_dialect"] == "sqlite"
    assert payload["llm_provider"] == "gemini"
    assert payload["total_documents"] == 0
    assert payload["indexed_documents"] == 0
    assert payload["total_collections"] == 0
    assert payload["gemini"]["configured"] is False
    assert payload["gemini"]["model"] == "gemini-3.5-flash-lite"
    assert "gemini_api_key" not in payload
    assert "ollama" not in payload


def test_swagger_openapi_docs_available(client: TestClient) -> None:
    """FastAPI OpenAPI schema and Swagger UI are served."""
    schema_resp = client.get("/openapi.json")
    assert schema_resp.status_code == 200
    assert schema_resp.json()["info"]["title"] == "ResearchMate"

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200


def test_database_models_and_relationships(client: TestClient) -> None:
    """Verify Collection and Document persistence and foreign-key SET NULL behavior."""
    session_factory = get_session_factory()
    with session_factory() as db:
        collection = Collection(name="Transformer Papers", description="Attention research")
        db.add(collection)
        db.flush()

        doc = Document(
            filename="attention.pdf",
            file_hash="a" * 64,
            file_path="data/uploads/attention.pdf",
            file_size_bytes=102400,
            title="Attention Is All You Need",
            page_count=15,
            status=DocumentStatus.INDEXED,
            chunk_count=42,
            collection_id=collection.id,
        )
        db.add(doc)
        db.commit()
        doc_id = doc.id
        collection_id = collection.id

    # Verify /api/system/info reflects persisted counts
    info_resp = client.get("/api/system/info")
    assert info_resp.status_code == 200
    assert info_resp.json()["total_documents"] == 1
    assert info_resp.json()["indexed_documents"] == 1
    assert info_resp.json()["total_collections"] == 1

    # Deleting collection should keep document and set collection_id to NULL
    with session_factory() as db:
        col = db.get(Collection, collection_id)
        assert col is not None
        db.delete(col)
        db.commit()

        persisted_doc = db.scalar(select(Document).where(Document.id == doc_id))
        assert persisted_doc is not None
        assert persisted_doc.collection_id is None


def test_domain_exception_handler(client: TestClient) -> None:
    """Registered domain exceptions return structured JSON error responses."""
    app = client.app

    @app.get("/api/test-not-found")
    def _raise_not_found() -> None:
        raise NotFoundError("Paper not found.")

    response = client.get("/api/test-not-found")
    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "not_found",
            "message": "Paper not found.",
        }
    }


def test_spa_static_serving_when_configured(tmp_path) -> None:
    """When static_dir exists, FastAPI serves index.html on root while preserving /api routes."""
    from app.core.config import Settings
    from app.database.db import init_db
    from app.main import create_app

    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>ResearchMate SPA</body></html>")

    data_dir = tmp_path / "data"
    cfg = Settings(
        app_env="test",
        data_dir=data_dir,
        upload_dir=data_dir / "uploads",
        chroma_persist_dir=data_dir / "chroma",
        database_url=f"sqlite:///{tmp_path / 'spa_test.db'}",
        static_dir=static_dir,
    )
    cfg.ensure_directories()
    init_db(cfg)
    app = create_app(settings=cfg)

    with TestClient(app) as spa_client:
        root_resp = spa_client.get("/")
        assert root_resp.status_code == 200
        assert "ResearchMate SPA" in root_resp.text

        health_resp = spa_client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
