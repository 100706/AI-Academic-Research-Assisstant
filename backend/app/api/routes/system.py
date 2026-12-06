"""System health and runtime diagnostics endpoints."""

from fastapi import APIRouter
from sqlalchemy import func, select, text

from app.api.deps import DbSessionDep, SettingsDep
from app.core.logging import get_logger
from app.database.models import Collection, Document, DocumentStatus
from app.schemas.system import GeminiStatus, HealthResponse, SystemInfoResponse

router = APIRouter(tags=["System"])
logger = get_logger(__name__)


@router.get("/health", response_model=HealthResponse)
def health_check(settings: SettingsDep, db: DbSessionDep) -> HealthResponse:
    """Verify application liveness and database connectivity."""
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        db_status = "error"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database=db_status,
    )


@router.get("/system/info", response_model=SystemInfoResponse)
async def system_info(settings: SettingsDep, db: DbSessionDep) -> SystemInfoResponse:
    """Return sanitized system configuration, DB counts, and Gemini API readiness."""
    total_documents = db.scalar(select(func.count()).select_from(Document)) or 0
    indexed_documents = (
        db.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.status == DocumentStatus.INDEXED)
        )
        or 0
    )
    total_collections = db.scalar(select(func.count()).select_from(Collection)) or 0

    return SystemInfoResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database_dialect="sqlite" if settings.is_sqlite else "postgresql",
        llm_provider="gemini",
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        default_top_k=settings.default_top_k,
        max_upload_size_mb=settings.max_upload_size_mb,
        total_documents=total_documents,
        indexed_documents=indexed_documents,
        total_collections=total_collections,
        gemini=GeminiStatus(
            configured=settings.has_gemini_key,
            model=settings.gemini_model,
            base_url=settings.gemini_base_url,
        ),
    )
