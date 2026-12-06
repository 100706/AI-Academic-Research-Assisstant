"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    """Central configuration for ResearchMate."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env", str(_ROOT_ENV)),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "ResearchMate"
    app_version: str = "0.1.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = True
    api_v1_prefix: str = "/api"
    log_level: str = "INFO"

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # Storage & Database
    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    chroma_persist_dir: Path = Path("./data/chroma")
    database_url: str = "sqlite:///./data/researchmate.db"
    static_dir: Path | None = None

    # Upload Limits & Security
    max_upload_size_mb: int = 50
    allowed_extensions: list[str] = Field(default_factory=lambda: [".pdf"])

    # Document Processing & Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    # Vector Store
    chroma_collection_name: str = "researchmate_papers"

    # Retrieval
    default_top_k: int = 5
    enable_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM Inference (Google Gemini API)
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_timeout_seconds: int = 120
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, value: int) -> int:
        if value < 100:
            raise ValueError("chunk_size must be at least 100 characters.")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        return value

    @field_validator("max_upload_size_mb", "default_top_k")
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Value must be at least 1.")
        return value

    @model_validator(mode="after")
    def validate_chunking_bounds(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload file size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_sqlite(self) -> bool:
        """Return True when configured database URL targets SQLite."""
        return self.database_url.startswith("sqlite")

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def ensure_directories(self) -> None:
        """Create local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


def _env_mtime_signature() -> tuple[float | None, ...]:
    """Return modification times of candidate .env files so edits reload cleanly."""
    candidates = (Path(".env"), Path("../.env"), _ROOT_ENV)
    return tuple(p.stat().st_mtime if p.exists() else None for p in candidates)


@lru_cache(maxsize=4)
def _cached_settings(signature: tuple[float | None, ...]) -> Settings:
    return Settings()


def get_settings() -> Settings:
    """Return cached application settings, refreshing if .env files change."""
    return _cached_settings(_env_mtime_signature())
