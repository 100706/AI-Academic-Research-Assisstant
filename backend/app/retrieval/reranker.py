"""Cross-encoder reranking and extractive context compression."""

from functools import lru_cache
import re
from threading import Lock
from typing import TYPE_CHECKING

from app.core.logging import get_logger
from app.vectorstore.chroma_service import RetrievedChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class CrossEncoderReranker:
    """Reranks candidate chunks using a Cross-Encoder model with offline fallback."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: "CrossEncoder | None" = None
        self._load_failed = False
        self._lock = Lock()

    def _get_model(self) -> "CrossEncoder | None":
        if self._load_failed:
            return None
        if self._model is None:
            with self._lock:
                if self._model is None and not self._load_failed:
                    try:
                        from sentence_transformers import CrossEncoder

                        logger.info(
                            "Loading CrossEncoder model '%s' on '%s'",
                            self.model_name,
                            self.device,
                        )
                        self._model = CrossEncoder(self.model_name, device=self.device)
                    except Exception as exc:
                        logger.warning(
                            "CrossEncoder '%s' unavailable (%s); falling back to lexical-semantic reranker.",
                            self.model_name,
                            exc,
                        )
                        self._load_failed = True
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score query-chunk pairs and return top_k reranked chunks."""
        if not chunks:
            return []

        model = self._get_model()
        if model is not None:
            pairs = [(query, chunk.text) for chunk in chunks]
            raw_scores = model.predict(pairs, show_progress_bar=False)
            scored = []
            for chunk, raw in zip(chunks, raw_scores):
                # Logistic squash to [0, 1] for consistent confidence thresholding
                import math

                prob = 1.0 / (1.0 + math.exp(-float(raw)))
                scored.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        score=round(prob, 4),
                        metadata=chunk.metadata,
                    )
                )
            scored.sort(key=lambda c: c.score, reverse=True)
            return scored[:top_k]

        # Deterministic lexical overlap + initial score blend fallback
        q_tokens = _tokenize(query)
        rescored: list[RetrievedChunk] = []
        for chunk in chunks:
            c_tokens = _tokenize(chunk.text)
            overlap = (
                len(q_tokens & c_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            )
            blended = round(0.6 * chunk.score + 0.4 * overlap, 4)
            rescored.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=blended,
                    metadata=chunk.metadata,
                )
            )
        rescored.sort(key=lambda c: c.score, reverse=True)
        return rescored[:top_k]


@lru_cache(maxsize=2)
def get_reranker(model_name: str, device: str = "cpu") -> CrossEncoderReranker:
    """Return a cached CrossEncoderReranker instance."""
    return CrossEncoderReranker(model_name=model_name, device=device)


def compress_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    max_sentences_per_chunk: int = 3,
    min_chunk_chars: int = 240,
) -> list[RetrievedChunk]:
    """Extractive context compression retaining highest-relevance sentences per chunk."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return chunks

    compressed: list[RetrievedChunk] = []
    for chunk in chunks:
        if len(chunk.text) <= min_chunk_chars:
            compressed.append(chunk)
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.text) if s.strip()]
        if len(sentences) <= max_sentences_per_chunk:
            compressed.append(chunk)
            continue

        scored_indices: list[tuple[float, int]] = []
        for idx, sent in enumerate(sentences):
            s_tokens = _tokenize(sent)
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            # Slight position bonus for lead sentence to preserve topic framing
            bonus = 0.05 if idx == 0 else 0.0
            scored_indices.append((overlap + bonus, idx))

        scored_indices.sort(key=lambda pair: pair[0], reverse=True)
        selected_indices = sorted(idx for _, idx in scored_indices[:max_sentences_per_chunk])
        compressed_text = " ".join(sentences[idx] for idx in selected_indices)

        compressed.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=compressed_text,
                score=chunk.score,
                metadata=chunk.metadata,
            )
        )
    return compressed
