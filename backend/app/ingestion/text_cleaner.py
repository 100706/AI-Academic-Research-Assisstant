"""Text cleaning and normalization for academic PDF pages."""

import re
import unicodedata

# Remove non-printable control characters while keeping tabs/newlines
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Join words hyphenated across line breaks (e.g., "trans-\nformer" -> "transformer")
_DEHYPHENATE_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
# Collapse runs of horizontal whitespace
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\u00a0]+")
# Collapse 3+ consecutive newlines into double newlines
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(raw_text: str) -> str:
    """Normalize extracted academic PDF text while preserving paragraph breaks."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _DEHYPHENATE_RE.sub(r"\1\2", text)

    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()
