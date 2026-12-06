"""Conservative academic metadata extraction from PDF metadata and opening pages.

Never invents missing metadata: returns None when a field cannot be reliably detected.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import re

from app.ingestion.pdf_loader import ExtractedPage
from app.ingestion.text_cleaner import clean_text

_GENERIC_TITLES = {
    "untitled",
    "document",
    "microsoft word",
    "latex",
    "paper",
    "article",
    "manuscript",
}

_GENERIC_AUTHORS = {
    "admin",
    "administrator",
    "user",
    "author",
    "unknown",
    "owner",
}

_PDF_DATE_YEAR_RE = re.compile(r"(?:D:)?((?:19|20)\d{2})")
_TEXT_YEAR_RE = re.compile(
    r"(?:arXiv:\s*\d{4}\.\d{4,5}|©|\(c\)|published|accepted|proceedings|conference|journal)?[^\n]{0,40}\b((?:19[89]\d|20[0-3]\d))\b",
    re.IGNORECASE,
)
_ABSTRACT_RE = re.compile(
    r"(?:^|\n)\s*(?:abstract|summary)\s*[:.\-]?\s*\n?(.*?)(?=\n\s*(?:keywords?|index terms|1\.?\s+introduction|i\.?\s+introduction|introduction)\b)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class PaperMetadata:
    """Extracted metadata for a research paper."""

    title: str | None
    authors: str | None
    publication_year: int | None
    abstract: str | None


def _is_meaningful_title(candidate: str) -> bool:
    stripped = candidate.strip()
    if len(stripped) < 5 or len(stripped) > 300:
        return False
    lowered = stripped.lower()
    if lowered in _GENERIC_TITLES:
        return False
    if lowered.endswith(".pdf") or lowered.endswith(".docx"):
        return False
    if sum(ch.isalpha() for ch in stripped) < 4:
        return False
    return True


def _extract_title(pdf_metadata: dict[str, str], first_page_clean: str) -> str | None:
    meta_title = pdf_metadata.get("title", "").strip()
    if _is_meaningful_title(meta_title):
        return meta_title

    # Conservative fallback: look at top non-header lines of page 1
    lines = [line.strip() for line in first_page_clean.splitlines() if line.strip()]
    for line in lines[:8]:
        lowered = line.lower()
        if lowered.startswith(("arxiv:", "http", "doi:", "proceedings", "accepted", "published")):
            continue
        if lowered in {"abstract", "introduction"}:
            break
        if _is_meaningful_title(line) and len(line.split()) >= 3:
            return line[:512]
    return None


def _extract_authors(pdf_metadata: dict[str, str]) -> str | None:
    raw_author = pdf_metadata.get("author", "").strip()
    if not raw_author:
        return None
    if raw_author.lower() in _GENERIC_AUTHORS:
        return None
    if len(raw_author) < 3:
        return None
    return raw_author[:500]


def _extract_publication_year(
    pdf_metadata: dict[str, str], first_page_clean: str
) -> int | None:
    current_year = datetime.now(timezone.utc).year + 1

    # Prefer explicit citation/arXiv/header year in page 1 text if unambiguous
    header_snippet = first_page_clean[:1800]
    arxiv_match = re.search(r"arXiv:\s*(\d{2})\d{2}\.\d{4,5}", header_snippet)
    if arxiv_match:
        year = 2000 + int(arxiv_match.group(1))
        if 1991 <= year <= current_year:
            return year

    for line in header_snippet.splitlines()[:15]:
        match = _TEXT_YEAR_RE.search(line)
        if match:
            year = int(match.group(1))
            if 1950 <= year <= current_year:
                return year

    # Fallback to PDF embedded creationDate / modDate if present
    for key in ("creationDate", "modDate"):
        raw_date = pdf_metadata.get(key, "")
        match = _PDF_DATE_YEAR_RE.search(raw_date)
        if match:
            year = int(match.group(1))
            if 1950 <= year <= current_year:
                return year

    return None


def _extract_abstract(pages_clean: list[str]) -> str | None:
    if not pages_clean:
        return None
    opening_text = "\n\n".join(pages_clean[:2])
    match = _ABSTRACT_RE.search(opening_text)
    if not match:
        return None

    abstract = re.sub(r"\s+", " ", match.group(1)).strip()
    if len(abstract) < 40 or len(abstract) > 4000:
        return None
    return abstract


def extract_metadata(
    pdf_metadata: dict[str, str], pages: list[ExtractedPage]
) -> PaperMetadata:
    """Extract title, authors, publication year, and abstract conservatively."""
    cleaned_pages = [clean_text(page.raw_text) for page in pages[:2]]
    first_page_clean = cleaned_pages[0] if cleaned_pages else ""

    return PaperMetadata(
        title=_extract_title(pdf_metadata, first_page_clean),
        authors=_extract_authors(pdf_metadata),
        publication_year=_extract_publication_year(pdf_metadata, first_page_clean),
        abstract=_extract_abstract(cleaned_pages),
    )
