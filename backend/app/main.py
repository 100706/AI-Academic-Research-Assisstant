"""FastAPI application entrypoint for ResearchMate."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, collections, comparison, documents, evaluation, summaries, system
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.database.db import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize directories, logging, and database schema on startup."""
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    setup_logging(settings.log_level)
    settings.ensure_directories()
    init_db(settings)
    logger.info(
        "%s v%s started (env=%s, db=%s)",
        settings.app_name,
        settings.app_version,
        settings.app_env,
        "sqlite" if settings.is_sqlite else "postgresql",
    )
    yield
    logger.info("%s shutting down.", settings.app_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-oriented AI Academic Research Assistant powered by "
            "Retrieval-Augmented Generation (RAG)."
        ),
        lifespan=lifespan,
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(system.router, prefix=cfg.api_v1_prefix)
    app.include_router(collections.router, prefix=cfg.api_v1_prefix)
    app.include_router(documents.router, prefix=cfg.api_v1_prefix)
    app.include_router(chat.router, prefix=cfg.api_v1_prefix)
    app.include_router(summaries.router, prefix=cfg.api_v1_prefix)
    app.include_router(comparison.router, prefix=cfg.api_v1_prefix)
    app.include_router(evaluation.router, prefix=cfg.api_v1_prefix)

    # Serve built React SPA when STATIC_DIR (or ./static) is present in production
    resolved_static = cfg.static_dir or (Path(__file__).resolve().parents[1] / "static")
    if resolved_static.exists() and (resolved_static / "index.html").is_file():
        assets_dir = resolved_static / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_html = resolved_static / "index.html"

        @app.get("/", include_in_schema=False)
        async def serve_spa_root() -> FileResponse:
            return FileResponse(index_html)

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/") or full_path in {"api", "docs", "openapi.json", "redoc"}:
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (resolved_static / full_path).resolve()
            if candidate.is_file() and candidate.is_relative_to(resolved_static.resolve()):
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app


app = create_app()
