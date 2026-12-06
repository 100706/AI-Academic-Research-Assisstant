"""REST endpoint for structured research paper summarization."""

from fastapi import APIRouter

from app.api.deps import DbSessionDep, LLMDep, VectorStoreDep
from app.schemas.research import SummarizeRequest, SummarizeResponse
from app.services import research_service

router = APIRouter(prefix="/research", tags=["Research Analysis"])


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize_document(
    payload: SummarizeRequest,
    db: DbSessionDep,
    vector_store: VectorStoreDep,
    llm_service: LLMDep,
) -> SummarizeResponse:
    """Generate a structured 8-section summary for an indexed research paper."""
    return await research_service.summarize_paper(
        db=db,
        payload=payload,
        vector_store=vector_store,
        llm_service=llm_service,
    )
