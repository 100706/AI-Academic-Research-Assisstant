"""REST endpoints for uploading, viewing, indexing, updating, and deleting research PDFs."""

from fastapi import APIRouter, File, Form, Query, UploadFile, status

from app.api.deps import DbSessionDep, EmbeddingDep, SettingsDep, VectorStoreDep
from app.database.models import DocumentStatus
from app.schemas.documents import (
    DocumentListResponse,
    DocumentPreviewResponse,
    DocumentResponse,
    DocumentUpdate,
    DocumentUploadResponse,
    ReindexRequest,
)
from app.services import document_service

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_documents(
    db: DbSessionDep,
    settings: SettingsDep,
    vector_store: VectorStoreDep,
    embedding_service: EmbeddingDep,
    files: list[UploadFile] = File(...),
    collection_id: str | None = Form(default=None),
    auto_index: bool = Form(default=True),
) -> DocumentUploadResponse:
    """Upload one or more PDF research papers, extract metadata, and optionally index vectors."""
    return await document_service.upload_and_extract_documents(
        db=db,
        settings=settings,
        files=files,
        collection_id=collection_id,
        auto_index=auto_index,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )


@router.post("/samples", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
def load_sample_documents(
    db: DbSessionDep,
    settings: SettingsDep,
    vector_store: VectorStoreDep,
    embedding_service: EmbeddingDep,
) -> DocumentUploadResponse:
    """Ingest and index bundled sample academic research papers."""
    return document_service.load_sample_papers(
        db=db,
        settings=settings,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    db: DbSessionDep,
    collection_id: str | None = Query(default=None),
    doc_status: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> DocumentListResponse:
    """List uploaded documents with optional collection and status filters."""
    return document_service.list_documents(
        db=db,
        collection_id=collection_id,
        status=doc_status,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, db: DbSessionDep) -> DocumentResponse:
    """Get metadata and processing status for a single document."""
    doc = document_service.get_document_or_404(db, document_id)
    return DocumentResponse.model_validate(doc)


@router.get("/{document_id}/preview", response_model=DocumentPreviewResponse)
def preview_document_pages(document_id: str, db: DbSessionDep) -> DocumentPreviewResponse:
    """Return cleaned extracted text per page for a document."""
    return document_service.get_document_preview(db, document_id)


@router.post("/{document_id}/reindex", response_model=DocumentResponse)
def reindex_document(
    document_id: str,
    db: DbSessionDep,
    settings: SettingsDep,
    vector_store: VectorStoreDep,
    embedding_service: EmbeddingDep,
    payload: ReindexRequest | None = None,
) -> DocumentResponse:
    """Re-chunk, re-embed, and update ChromaDB vectors for a document."""
    return document_service.reindex_document(
        db=db,
        settings=settings,
        document_id=document_id,
        vector_store=vector_store,
        embedding_service=embedding_service,
        chunk_size=payload.chunk_size if payload else None,
        chunk_overlap=payload.chunk_overlap if payload else None,
    )


@router.patch("/{document_id}", response_model=DocumentResponse)
def update_document(
    document_id: str,
    payload: DocumentUpdate,
    db: DbSessionDep,
    vector_store: VectorStoreDep,
) -> DocumentResponse:
    """Assign or remove a document's collection."""
    return document_service.update_document(
        db=db,
        document_id=document_id,
        payload=payload,
        vector_store=vector_store,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    db: DbSessionDep,
    vector_store: VectorStoreDep,
) -> None:
    """Delete a document record, its ChromaDB vectors, and its stored PDF file."""
    document_service.delete_document(db, document_id, vector_store=vector_store)
