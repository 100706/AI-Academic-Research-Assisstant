"""Service layer for PDF upload, validation, extraction, indexing, and deletion."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import uuid

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, ResearchMateError, ValidationError
from app.core.logging import get_logger
from app.database.models import Collection, Document, DocumentStatus
from app.embeddings.embedding_service import EmbeddingProvider
from app.ingestion.chunker import chunk_pages
from app.ingestion.metadata_extractor import extract_metadata
from app.ingestion.pdf_loader import load_pdf, validate_pdf_bytes
from app.ingestion.text_cleaner import clean_text
from app.schemas.documents import (
    DocumentListResponse,
    DocumentPreviewResponse,
    DocumentResponse,
    DocumentUpdate,
    DocumentUploadResponse,
    ExtractedPagePreview,
    UploadFileError,
)
from app.vectorstore.chroma_service import ChromaVectorStore

logger = get_logger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "document.pdf").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:200]


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int, filename: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValidationError(
                f"File '{filename}' exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def index_document(
    db: Session,
    settings: Settings,
    doc: Document,
    vector_store: ChromaVectorStore,
    embedding_service: EmbeddingProvider,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> Document:
    """Chunk, embed, and upsert a document into ChromaDB."""
    effective_chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    effective_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    doc.status = DocumentStatus.PROCESSING
    doc.error_message = None
    db.commit()

    try:
        extracted = load_pdf(Path(doc.file_path))
        chunks = chunk_pages(
            document_id=doc.id,
            filename=doc.filename,
            pages=extracted.pages,
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
            title=doc.title,
            authors=doc.authors,
            publication_year=doc.publication_year,
            collection_id=doc.collection_id,
        )
        if not chunks:
            raise ValidationError(
                f"Document '{doc.filename}' produced zero text chunks after cleaning."
            )

        embeddings = embedding_service.embed_documents([chunk.text for chunk in chunks])
        vector_store.delete_document_chunks(doc.id)
        vector_store.upsert_chunks(chunks, embeddings)

        doc.status = DocumentStatus.INDEXED
        doc.chunk_count = len(chunks)
        doc.indexed_at = datetime.now(timezone.utc)
        doc.error_message = None
        db.commit()
        db.refresh(doc)
        logger.info(
            "Indexed document '%s' (id=%s, chunks=%d)",
            doc.filename,
            doc.id,
            len(chunks),
        )
        return doc
    except Exception as exc:
        doc.status = DocumentStatus.FAILED
        doc.error_message = str(exc)[:1000]
        db.commit()
        db.refresh(doc)
        raise


async def upload_and_extract_documents(
    db: Session,
    settings: Settings,
    files: list[UploadFile],
    collection_id: str | None = None,
    auto_index: bool = True,
    vector_store: ChromaVectorStore | None = None,
    embedding_service: EmbeddingProvider | None = None,
) -> DocumentUploadResponse:
    """Validate, store, extract, and optionally index one or more PDF documents."""
    if not files:
        raise ValidationError("At least one PDF file must be provided.")

    if collection_id is not None:
        collection = db.get(Collection, collection_id)
        if collection is None:
            raise NotFoundError(f"Collection '{collection_id}' not found.")

    settings.ensure_directories()
    uploaded_docs: list[DocumentResponse] = []
    errors: list[UploadFileError] = []
    first_error: ResearchMateError | None = None

    for upload in files:
        raw_name = Path(upload.filename or "document.pdf").name
        ext = Path(raw_name).suffix.lower()

        try:
            if ext not in [e.lower() for e in settings.allowed_extensions]:
                raise ValidationError(
                    f"Unsupported file type '{ext or 'unknown'}' for '{raw_name}'. Only PDF files are allowed."
                )

            data = await _read_upload_with_limit(
                upload, settings.max_upload_size_bytes, raw_name
            )
            validate_pdf_bytes(data, raw_name)

            file_hash = hashlib.sha256(data).hexdigest()
            existing = db.scalar(select(Document).where(Document.file_hash == file_hash))
            if existing is not None:
                raise ConflictError(
                    f"Duplicate document '{raw_name}': identical file already exists as '{existing.filename}'."
                )

            doc_id = str(uuid.uuid4())
            safe_name = _sanitize_filename(raw_name)
            dest_path = settings.upload_dir / f"{doc_id}_{safe_name}"
            dest_path.write_bytes(data)

            try:
                extracted = load_pdf(dest_path)
                metadata = extract_metadata(extracted.pdf_metadata, extracted.pages)

                doc = Document(
                    id=doc_id,
                    filename=raw_name[:255],
                    file_hash=file_hash,
                    file_path=str(dest_path),
                    file_size_bytes=len(data),
                    title=metadata.title,
                    authors=metadata.authors,
                    publication_year=metadata.publication_year,
                    abstract=metadata.abstract,
                    page_count=extracted.page_count,
                    status=DocumentStatus.EXTRACTED,
                    error_message=None,
                    chunk_count=0,
                    collection_id=collection_id,
                )
                db.add(doc)
                db.commit()
                db.refresh(doc)

                if auto_index and vector_store is not None and embedding_service is not None:
                    doc = index_document(
                        db=db,
                        settings=settings,
                        doc=doc,
                        vector_store=vector_store,
                        embedding_service=embedding_service,
                    )

                uploaded_docs.append(DocumentResponse.model_validate(doc))
                logger.info(
                    "Processed PDF '%s' (id=%s, pages=%d, status=%s)",
                    doc.filename,
                    doc.id,
                    extracted.page_count,
                    doc.status.value,
                )
            except Exception:
                dest_path.unlink(missing_ok=True)
                db.rollback()
                # If the document row had already been committed before indexing failed, delete it cleanly
                orphan = db.get(Document, doc_id)
                if orphan is not None:
                    db.delete(orphan)
                    db.commit()
                raise
        except ResearchMateError as exc:
            if first_error is None:
                first_error = exc
            errors.append(
                UploadFileError(filename=raw_name, code=exc.code, message=exc.message)
            )
        finally:
            await upload.close()

    if not uploaded_docs and first_error is not None:
        raise first_error

    return DocumentUploadResponse(documents=uploaded_docs, errors=errors)


def reindex_document(
    db: Session,
    settings: Settings,
    document_id: str,
    vector_store: ChromaVectorStore,
    embedding_service: EmbeddingProvider,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> DocumentResponse:
    """Re-chunk, re-embed, and update vectors for an existing document."""
    doc = get_document_or_404(db, document_id)
    updated = index_document(
        db=db,
        settings=settings,
        doc=doc,
        vector_store=vector_store,
        embedding_service=embedding_service,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return DocumentResponse.model_validate(updated)


def list_documents(
    db: Session,
    collection_id: str | None = None,
    status: DocumentStatus | None = None,
    limit: int = 100,
    offset: int = 0,
) -> DocumentListResponse:
    """List documents with optional collection/status filtering."""
    filters = []
    if collection_id is not None:
        filters.append(Document.collection_id == collection_id)
    if status is not None:
        filters.append(Document.status == status)

    count_stmt = select(func.count()).select_from(Document)
    items_stmt = select(Document).order_by(Document.uploaded_at.desc()).limit(limit).offset(offset)

    if filters:
        count_stmt = count_stmt.where(*filters)
        items_stmt = items_stmt.where(*filters)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(items_stmt).all()
    return DocumentListResponse(
        total=int(total),
        documents=[DocumentResponse.model_validate(row) for row in rows],
    )


def get_document_or_404(db: Session, document_id: str) -> Document:
    """Fetch a document by ID or raise NotFoundError."""
    doc = db.get(Document, document_id)
    if doc is None:
        raise NotFoundError(f"Document '{document_id}' not found.")
    return doc


def update_document(
    db: Session,
    document_id: str,
    payload: DocumentUpdate,
    vector_store: ChromaVectorStore | None = None,
) -> DocumentResponse:
    """Update a document's collection assignment and sync vector metadata."""
    doc = get_document_or_404(db, document_id)
    if payload.collection_id is not None:
        col = db.get(Collection, payload.collection_id)
        if col is None:
            raise NotFoundError(f"Collection '{payload.collection_id}' not found.")
    doc.collection_id = payload.collection_id
    db.commit()
    db.refresh(doc)

    if vector_store is not None:
        vector_store.update_document_collection(doc.id, payload.collection_id)

    return DocumentResponse.model_validate(doc)


def get_document_preview(db: Session, document_id: str) -> DocumentPreviewResponse:
    """Extract and clean page text for an uploaded document."""
    doc = get_document_or_404(db, document_id)
    extracted = load_pdf(Path(doc.file_path))
    pages = [
        ExtractedPagePreview(
            page_number=page.page_number,
            text=clean_text(page.raw_text),
        )
        for page in extracted.pages
    ]
    return DocumentPreviewResponse(
        document_id=doc.id,
        filename=doc.filename,
        page_count=extracted.page_count,
        pages=pages,
    )


def delete_document(
    db: Session,
    document_id: str,
    vector_store: ChromaVectorStore | None = None,
) -> None:
    """Delete a document record, its vector embeddings, and its stored PDF file."""
    doc = get_document_or_404(db, document_id)
    file_path = Path(doc.file_path)
    if vector_store is not None:
        vector_store.delete_document_chunks(doc.id)
    db.delete(doc)
    db.commit()
    file_path.unlink(missing_ok=True)


def load_sample_papers(
    db: Session,
    settings: Settings,
    vector_store: ChromaVectorStore,
    embedding_service: EmbeddingProvider,
) -> DocumentUploadResponse:
    """Ingest bundled sample academic PDFs if not already present."""
    sample_dir = Path(__file__).resolve().parent.parent.parent.parent / "sample_papers"
    if not sample_dir.exists():
        raise NotFoundError("Sample papers directory not found.")

    pdf_paths = sorted(sample_dir.glob("*.pdf"))
    if not pdf_paths:
        raise NotFoundError("No sample PDF files found.")

    settings.ensure_directories()
    uploaded: list[DocumentResponse] = []
    errors: list[UploadFileError] = []

    for src in pdf_paths:
        data = src.read_bytes()
        file_hash = hashlib.sha256(data).hexdigest()
        existing = db.scalar(select(Document).where(Document.file_hash == file_hash))
        if existing is not None:
            errors.append(
                UploadFileError(
                    filename=src.name,
                    code="conflict",
                    message=f"Already uploaded as '{existing.filename}'.",
                )
            )
            continue

        doc_id = str(uuid.uuid4())
        dest_path = settings.upload_dir / f"{doc_id}_{_sanitize_filename(src.name)}"
        dest_path.write_bytes(data)
        try:
            extracted = load_pdf(dest_path)
            metadata = extract_metadata(extracted.pdf_metadata, extracted.pages)
            doc = Document(
                id=doc_id,
                filename=src.name,
                file_hash=file_hash,
                file_path=str(dest_path),
                file_size_bytes=len(data),
                title=metadata.title,
                authors=metadata.authors,
                publication_year=metadata.publication_year,
                abstract=metadata.abstract,
                page_count=extracted.page_count,
                status=DocumentStatus.EXTRACTED,
                error_message=None,
                chunk_count=0,
            )
            db.add(doc)
            db.commit()
            db.refresh(doc)
            doc = index_document(
                db=db,
                settings=settings,
                doc=doc,
                vector_store=vector_store,
                embedding_service=embedding_service,
            )
            uploaded.append(DocumentResponse.model_validate(doc))
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            db.rollback()
            errors.append(
                UploadFileError(filename=src.name, code="sample_error", message=str(exc))
            )

    return DocumentUploadResponse(documents=uploaded, errors=errors)
