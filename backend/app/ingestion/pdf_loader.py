"""PDF loading and page-level text extraction using PyMuPDF."""

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from app.core.exceptions import ValidationError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted raw text for a single 1-indexed PDF page."""

    page_number: int
    raw_text: str


@dataclass(frozen=True)
class ExtractedPDF:
    """Result of loading and extracting text and embedded metadata from a PDF."""

    page_count: int
    pages: list[ExtractedPage] = field(default_factory=list)
    pdf_metadata: dict[str, str] = field(default_factory=dict)


def validate_pdf_bytes(data: bytes, filename: str) -> None:
    """Verify non-empty PDF payload with a valid %PDF- header."""
    if not data:
        raise ValidationError(f"Uploaded file '{filename}' is empty.")
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        raise ValidationError(
            f"Uploaded file '{filename}' is not a valid PDF document."
        )


def load_pdf(file_path: Path) -> ExtractedPDF:
    """Extract page-by-page text and document info from a PDF file.

    Raises ValidationError on corrupted, encrypted, or unreadable PDFs.
    """
    if not file_path.exists():
        raise ValidationError(f"PDF file not found at '{file_path.name}'.")

    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:
        logger.warning("Failed to open PDF '%s': %s", file_path.name, exc)
        raise ValidationError(
            f"Unable to open PDF '{file_path.name}'. The file may be malformed or corrupted."
        ) from exc

    try:
        if doc.needs_pass:
            raise ValidationError(
                f"PDF '{file_path.name}' is password-protected and cannot be indexed."
            )

        page_count = doc.page_count
        if page_count == 0:
            raise ValidationError(f"PDF '{file_path.name}' contains zero pages.")

        raw_meta = doc.metadata or {}
        pdf_metadata = {
            str(k): str(v).strip()
            for k, v in raw_meta.items()
            if isinstance(v, str) and v.strip()
        }

        pages: list[ExtractedPage] = []
        non_empty_pages = 0
        for idx in range(page_count):
            page = doc.load_page(idx)
            text = page.get_text("text") or ""
            if text.strip():
                non_empty_pages += 1
            pages.append(ExtractedPage(page_number=idx + 1, raw_text=text))

        if non_empty_pages == 0:
            raise ValidationError(
                f"PDF '{file_path.name}' contains no extractable text (e.g., scanned image-only PDF)."
            )

        return ExtractedPDF(
            page_count=page_count,
            pages=pages,
            pdf_metadata=pdf_metadata,
        )
    except ValidationError:
        raise
    except Exception as exc:
        logger.warning("Failed during PDF extraction of '%s': %s", file_path.name, exc)
        raise ValidationError(
            f"Failed to extract text from PDF '{file_path.name}'."
        ) from exc
    finally:
        doc.close()
