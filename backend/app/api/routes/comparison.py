"""REST endpoint for structured multi-paper comparison."""

from fastapi import APIRouter

from app.api.deps import DbSessionDep, EmbeddingDep, LLMDep, VectorStoreDep
from app.schemas.research import CompareRequest, CompareResponse
from app.services import research_service

router = APIRouter(prefix="/research", tags=["Research Analysis"])


@router.post("/compare", response_model=CompareResponse)
async def compare_documents(
    payload: CompareRequest,
    db: DbSessionDep,
    embedding_service: EmbeddingDep,
    vector_store: VectorStoreDep,
    llm_service: LLMDep,
) -> CompareResponse:
    """Compare two or more indexed research papers across structured academic dimensions."""
    return await research_service.compare_papers(
        db=db,
        payload=payload,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )
