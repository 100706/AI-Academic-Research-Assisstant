"""Schemas for system health and runtime configuration diagnostics."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness and database readiness payload."""

    status: str
    app_name: str
    version: str
    environment: str
    database: str


class GeminiStatus(BaseModel):
    """Configuration readiness for Google Gemini API (never exposes API key)."""

    configured: bool
    model: str
    base_url: str


class SystemInfoResponse(BaseModel):
    """Sanitized runtime configuration and index statistics."""

    app_name: str
    version: str
    environment: str
    database_dialect: str
    llm_provider: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    default_top_k: int
    max_upload_size_mb: int
    total_documents: int
    indexed_documents: int
    total_collections: int
    gemini: GeminiStatus
