"""Service layer for managing research paper collections."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.database.models import Collection, Document
from app.schemas.documents import CollectionCreate, CollectionResponse, CollectionUpdate
from app.vectorstore.chroma_service import ChromaVectorStore


def _to_collection_response(collection: Collection, doc_count: int) -> CollectionResponse:
    return CollectionResponse(
        id=collection.id,
        name=collection.name,
        description=collection.description,
        document_count=doc_count,
        created_at=collection.created_at,
        updated_at=collection.updated_at,
    )


def create_collection(db: Session, payload: CollectionCreate) -> CollectionResponse:
    """Create a uniquely named research collection."""
    name = payload.name.strip()
    existing = db.scalar(select(Collection).where(func.lower(Collection.name) == name.lower()))
    if existing is not None:
        raise ConflictError(f"Collection '{name}' already exists.")

    collection = Collection(
        name=name,
        description=payload.description.strip() if payload.description else None,
    )
    db.add(collection)
    db.commit()
    db.refresh(collection)
    return _to_collection_response(collection, doc_count=0)


def list_collections(db: Session) -> list[CollectionResponse]:
    """List all collections ordered by creation time descending with paper counts."""
    stmt = (
        select(Collection, func.count(Document.id))
        .outerjoin(Document, Document.collection_id == Collection.id)
        .group_by(Collection.id)
        .order_by(Collection.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [_to_collection_response(col, int(count)) for col, count in rows]


def get_collection_or_404(db: Session, collection_id: str) -> Collection:
    """Fetch a collection by ID or raise NotFoundError."""
    collection = db.get(Collection, collection_id)
    if collection is None:
        raise NotFoundError(f"Collection '{collection_id}' not found.")
    return collection


def update_collection(
    db: Session, collection_id: str, payload: CollectionUpdate
) -> CollectionResponse:
    """Update collection name or description."""
    collection = get_collection_or_404(db, collection_id)

    if payload.name is not None:
        new_name = payload.name.strip()
        existing = db.scalar(
            select(Collection).where(
                func.lower(Collection.name) == new_name.lower(),
                Collection.id != collection_id,
            )
        )
        if existing is not None:
            raise ConflictError(f"Collection '{new_name}' already exists.")
        collection.name = new_name

    if payload.description is not None:
        collection.description = payload.description.strip() or None

    db.commit()
    db.refresh(collection)

    doc_count = (
        db.scalar(
            select(func.count()).select_from(Document).where(Document.collection_id == collection.id)
        )
        or 0
    )
    return _to_collection_response(collection, int(doc_count))


def delete_collection(
    db: Session,
    collection_id: str,
    vector_store: ChromaVectorStore | None = None,
) -> None:
    """Delete a collection; documents remain stored with collection_id set to NULL."""
    collection = get_collection_or_404(db, collection_id)
    member_ids = list(
        db.scalars(select(Document.id).where(Document.collection_id == collection_id)).all()
    )
    db.delete(collection)
    db.commit()
    if vector_store is not None:
        for doc_id in member_ids:
            vector_store.update_document_collection(doc_id, None)
