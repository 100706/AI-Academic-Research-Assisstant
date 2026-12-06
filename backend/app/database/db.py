"""Modular database engine and session lifecycle management.

Supports SQLite initially and allows swapping DATABASE_URL to PostgreSQL
without changing application repositories or route dependencies.
"""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import Settings, get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for the target database dialect."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def init_engine(settings: Settings | None = None) -> Engine:
    """Initialize global engine and session factory from settings."""
    global _engine, _session_factory
    cfg = settings or get_settings()
    if cfg.is_sqlite:
        cfg.ensure_directories()
    _engine = create_db_engine(cfg.database_url)
    _session_factory = sessionmaker(
        bind=_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    return _engine


def get_engine() -> Engine:
    """Return initialized SQLAlchemy engine, creating it on first use."""
    if _engine is None:
        return init_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return initialized session factory."""
    if _session_factory is None:
        init_engine()
    assert _session_factory is not None
    return _session_factory


def init_db(settings: Settings | None = None) -> None:
    """Create database tables if they do not exist."""
    import app.database.models  # noqa: F401 - ensure models are registered on Base

    engine = init_engine(settings) if settings is not None else get_engine()
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
