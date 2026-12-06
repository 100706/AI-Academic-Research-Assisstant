"""Shared FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.db import get_db
from app.embeddings.embedding_service import (
    EmbeddingProvider,
    get_embedding_service,
)
from app.generation.llm_service import GeminiLLMService, LLMProvider
from app.vectorstore.chroma_service import ChromaVectorStore, get_vector_store

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbSessionDep = Annotated[Session, Depends(get_db)]


def get_embedding_provider(settings: SettingsDep) -> EmbeddingProvider:
    """Provide the configured SentenceTransformer embedding service."""
    return get_embedding_service(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
    )


def get_chroma_store(settings: SettingsDep) -> ChromaVectorStore:
    """Provide the configured persistent ChromaDB vector store."""
    return get_vector_store(
        persist_directory=str(settings.chroma_persist_dir.resolve()),
        collection_name=settings.chroma_collection_name,
    )


def get_llm_provider(settings: SettingsDep) -> LLMProvider:
    """Provide the configured Gemini API LLM service."""
    return GeminiLLMService(
        api_key=settings.gemini_api_key,
        default_model=settings.gemini_model,
        base_url=settings.gemini_base_url,
        timeout_seconds=settings.gemini_timeout_seconds,
        default_temperature=settings.llm_temperature,
        default_max_tokens=settings.llm_max_tokens,
    )


EmbeddingDep = Annotated[EmbeddingProvider, Depends(get_embedding_provider)]
VectorStoreDep = Annotated[ChromaVectorStore, Depends(get_chroma_store)]
LLMDep = Annotated[LLMProvider, Depends(get_llm_provider)]
