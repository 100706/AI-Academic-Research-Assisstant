"""Pydantic schemas for structured paper summarization and multi-paper comparison."""

from pydantic import BaseModel, Field

from app.schemas.chat import CitationSchema


class SummarizeRequest(BaseModel):
    """Request to generate a structured academic summary of a paper."""

    document_id: str
    model: str | None = None
    max_chunks: int = Field(default=12, ge=3, le=30)


class StructuredSummary(BaseModel):
    """Eight-part structured research summary."""

    research_problem: str
    research_objectives: str
    proposed_methodology: str
    dataset_used: str
    key_findings: str
    results: str
    limitations: str
    future_scope: str


class SummarizeResponse(BaseModel):
    """Structured summary output with verified source citations."""

    document_id: str
    filename: str
    title: str | None
    summary: StructuredSummary
    citations: list[CitationSchema]
    model: str | None
    latency_ms: float


class CompareRequest(BaseModel):
    """Request to compare two or more research papers."""

    document_ids: list[str] = Field(..., min_length=2, max_length=6)
    focus_topic: str | None = Field(default=None, max_length=500)
    model: str | None = None


class ComparedPaperInfo(BaseModel):
    """Metadata of a paper included in a comparison."""

    document_id: str
    filename: str
    title: str | None
    authors: str | None
    publication_year: int | None


class ComparisonCell(BaseModel):
    """Per-paper entry for a comparison dimension, grounded in stated paper text."""

    document_id: str
    stated_in_paper: str
    page_references: list[int] = Field(default_factory=list)


class ComparisonRow(BaseModel):
    """One row of the structured comparison table."""

    dimension: str
    cells: list[ComparisonCell]
    ai_interpretation: str


class CompareResponse(BaseModel):
    """Structured multi-paper comparison separating stated facts from AI interpretation."""

    papers: list[ComparedPaperInfo]
    table: list[ComparisonRow]
    overall_ai_interpretation: str
    citations: list[CitationSchema]
    model: str | None
    latency_ms: float
