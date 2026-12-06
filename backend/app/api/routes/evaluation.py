"""REST endpoints for running and viewing RAG evaluation benchmarks."""

from fastapi import APIRouter

from app.api.deps import DbSessionDep, EmbeddingDep, LLMDep, SettingsDep
from app.evaluation import evaluator
from app.schemas.evaluation import EvaluationRunRequest, EvaluationRunResponse

router = APIRouter(prefix="/evaluation", tags=["RAG Evaluation"])


@router.post("/run", response_model=EvaluationRunResponse)
async def run_rag_evaluation(
    db: DbSessionDep,
    settings: SettingsDep,
    embedding_service: EmbeddingDep,
    llm_service: LLMDep,
    payload: EvaluationRunRequest | None = None,
) -> EvaluationRunResponse:
    """Execute the RAG evaluation suite and persist measured metrics."""
    return await evaluator.run_evaluation(
        db=db,
        settings=settings,
        payload=payload or EvaluationRunRequest(),
        embedding_service=embedding_service,
        llm_service=llm_service,
    )


@router.get("/results", response_model=list[EvaluationRunResponse])
def get_evaluation_results(db: DbSessionDep) -> list[EvaluationRunResponse]:
    """Retrieve stored RAG evaluation runs ordered newest first."""
    return evaluator.list_evaluation_results(db=db)
