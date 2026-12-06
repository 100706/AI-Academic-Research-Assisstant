"""Pydantic schemas for research collections and documents."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.database.models import DocumentStatus
from app.schemas.common import ORMModel


class CollectionCreate(BaseModel):
    """Payload to create a new research collection."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class CollectionUpdate(BaseModel):
    """Payload to update an existing research collection."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class CollectionResponse(ORMModel):
    """Serialized research collection with paper count."""

    id: str
    name: str
    description: str | None
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentUpdate(BaseModel):
    """Payload to update document collection assignment."""

    collection_id: str | None = None


class DocumentResponse(ORMModel):
    """Serialized research paper metadata and indexing state."""

    id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    title: str | None
    authors: str | None
    publication_year: int | None
    abstract: str | None
    page_count: int | None
    status: DocumentStatus
    error_message: str | None
    chunk_count: int
    collection_id: str | None
    uploaded_at: datetime
    indexed_at: datetime | None
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of uploaded research papers."""

    total: int
    documents: list[DocumentResponse]


class UploadFileError(BaseModel):
    """Per-file upload failure detail during multi-file upload."""

    filename: str
    code: str
    message: str


class DocumentUploadResponse(BaseModel):
    """Result of uploading one or more research papers."""

    documents: list[DocumentResponse]
    errors: list[UploadFileError] = Field(default_factory=list)


class ExtractedPagePreview(BaseModel):
    """Cleaned extracted text for a single PDF page."""

    page_number: int
    text: str


class DocumentPreviewResponse(BaseModel):
    """Extracted and cleaned page text preview for a document."""

    document_id: str
    filename: str
    page_count: int
    pages: list[ExtractedPagePreview]


class ReindexRequest(BaseModel):
    """Optional chunking overrides for re-indexing a document."""

    chunk_size: int | None = Field(default=None, ge=100, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=4000)

