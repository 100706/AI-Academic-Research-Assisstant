"""Pydantic schemas for grounded research chat and citations."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class CitationSchema(BaseModel):
    """Verified source citation returned alongside an answer."""

    source_index: int
    document_id: str
    document_name: str
    title: str | None = None
    page_number: int
    chunk_id: str
    score: float
    passage: str


class RetrievalOptions(BaseModel):
    """Configurable RAG retrieval parameters."""

    top_k: int | None = Field(default=None, ge=1, le=20)
    use_hybrid: bool = False
    use_mmr: bool = False
    use_multi_query: bool = False
    use_query_rewrite: bool = False
    use_reranker: bool = False
    use_context_compression: bool = False
    min_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    publication_year: int | None = None


class ChatRequest(BaseModel):
    """Request payload for asking a research question."""

    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    document_ids: list[str] | None = None
    collection_id: str | None = None
    model: str | None = None
    retrieval: RetrievalOptions = Field(default_factory=RetrievalOptions)


class ChatResponse(BaseModel):
    """Grounded assistant response with verified source citations and latencies."""

    session_id: str
    message_id: str
    answer: str
    citations: list[CitationSchema]
    insufficient_evidence: bool
    model: str | None
    retrieval_latency_ms: float
    generation_latency_ms: float
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)


class ChatMessageSchema(BaseModel):
    """Persisted conversational turn."""

    id: str
    role: str
    content: str
    citations: list[CitationSchema] = Field(default_factory=list)
    created_at: datetime


class ChatSessionSummary(BaseModel):
    """Summary metadata for a saved chat session."""

    id: str
    title: str
    collection_id: str | None
    message_count: int
    created_at: datetime
    updated_at: datetime


class ChatHistoryResponse(BaseModel):
    """Chat sessions list and optional detailed message history."""

    sessions: list[ChatSessionSummary]
    active_session_id: str | None = None
    messages: list[ChatMessageSchema] = Field(default_factory=list)
