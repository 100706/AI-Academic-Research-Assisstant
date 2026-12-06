"""Pydantic schemas for RAG evaluation runs and metrics."""

from datetime import datetime

from pydantic import BaseModel, Field


class EvaluationRunRequest(BaseModel):
    """Configuration for running a RAG evaluation benchmark."""

    top_k: int = Field(default=4, ge=1, le=15)
    use_hybrid: bool = False
    use_mmr: bool = False
    use_reranker: bool = False
    model: str | None = None


class EvaluationQuestionResult(BaseModel):
    """Measured retrieval and generation metrics for a single benchmark question."""

    question: str
    expected_answer: str
    generated_answer: str
    retrieved_sources: list[str]
    context_precision: float
    context_recall: float
    answer_relevance: float
    faithfulness: float
    retrieval_latency_ms: float
    response_latency_ms: float


class EvaluationMetricsSummary(BaseModel):
    """Aggregate metrics across all evaluated questions."""

    context_precision: float
    context_recall: float
    answer_relevance: float
    faithfulness: float
    avg_retrieval_latency_ms: float
    avg_response_latency_ms: float
    total_questions: int
    llm_mode: str


class EvaluationRunResponse(BaseModel):
    """Persisted evaluation run record."""

    id: str
    dataset_name: str
    model_name: str
    embedding_model: str
    metrics: EvaluationMetricsSummary
    details: list[EvaluationQuestionResult]
    created_at: datetime
