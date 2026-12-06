"""REST endpoints for managing research collections."""

from fastapi import APIRouter, status

from app.api.deps import DbSessionDep, VectorStoreDep
from app.schemas.documents import CollectionCreate, CollectionResponse, CollectionUpdate
from app.services import collection_service

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.post("", response_model=CollectionResponse, status_code=status.HTTP_201_CREATED)
def create_collection(payload: CollectionCreate, db: DbSessionDep) -> CollectionResponse:
    """Create a new research paper collection."""
    return collection_service.create_collection(db, payload)


@router.get("", response_model=list[CollectionResponse])
def list_collections(db: DbSessionDep) -> list[CollectionResponse]:
    """List all research collections with document counts."""
    return collection_service.list_collections(db)


@router.patch("/{collection_id}", response_model=CollectionResponse)
def update_collection(
    collection_id: str, payload: CollectionUpdate, db: DbSessionDep
) -> CollectionResponse:
    """Update a collection's name or description."""
    return collection_service.update_collection(db, collection_id, payload)


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_collection(
    collection_id: str, db: DbSessionDep, vector_store: VectorStoreDep
) -> None:
    """Delete a collection without deleting its member documents."""
    collection_service.delete_collection(db, collection_id, vector_store=vector_store)
