"""Pytest fixtures for isolated database, vector store, and FastAPI client testing."""

from collections.abc import Generator
import hashlib
import math
from pathlib import Path
import re

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_embedding_provider, get_llm_provider
from app.core.config import Settings, get_settings
from app.database.db import init_db
from app.generation.llm_service import LLMResponse
from app.main import create_app


class DeterministicTestEmbeddingProvider:
    """Lightweight offline embedding provider using hashed token projections.

    Produces normalized dense vectors where semantically overlapping texts have
    higher cosine similarity, enabling fast offline ChromaDB integration tests.
    """

    model_name = "test-deterministic-hash-128"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class RecordingTestLLMProvider:
    """Deterministic test LLM provider that records prompts and cites retrieved sources."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.next_response: str | None = None

    async def generate(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        content = self.next_response or (
            "Based on the retrieved excerpts, multi-head self-attention models global dependencies "
            "[Document: attention.pdf, Page: 1]."
        )
        return LLMResponse(
            content=content,
            model=model or "test-llama3.1",
            latency_ms=12.5,
            prompt_tokens=100,
            completion_tokens=24,
        )


@pytest.fixture()
def llm_provider() -> RecordingTestLLMProvider:
    """Return a recording test LLM provider."""
    return RecordingTestLLMProvider()


@pytest.fixture()
def embedding_provider() -> DeterministicTestEmbeddingProvider:
    """Return an offline deterministic embedding provider for tests."""
    return DeterministicTestEmbeddingProvider()


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated settings pointing at a temporary directory and SQLite DB."""
    data_dir = tmp_path / "data"
    return Settings(
        app_env="test",
        debug=False,
        data_dir=data_dir,
        upload_dir=data_dir / "uploads",
        chroma_persist_dir=data_dir / "chroma",
        chroma_collection_name="test_researchmate_papers",
        database_url=f"sqlite:///{tmp_path / 'test_researchmate.db'}",
        gemini_api_key=None,
    )


@pytest.fixture()
def client(
    test_settings: Settings,
    embedding_provider: DeterministicTestEmbeddingProvider,
    llm_provider: RecordingTestLLMProvider,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient backed by isolated SQLite and ChromaDB."""
    test_settings.ensure_directories()
    init_db(test_settings)

    app = create_app(settings=test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_embedding_provider] = lambda: embedding_provider
    app.dependency_overrides[get_llm_provider] = lambda: llm_provider

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
