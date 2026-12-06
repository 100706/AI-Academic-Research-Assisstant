"""Sentence Transformers embedding service with lazy model caching."""

from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Protocol

from app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


class EmbeddingProvider(Protocol):
    """Interface for dense text embedding providers."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks into float vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into a float vector."""


class SentenceTransformerEmbeddingService:
    """Generates normalized dense embeddings using Sentence Transformers."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: "SentenceTransformer | None" = None
        self._lock = Lock()

    def _get_model(self) -> "SentenceTransformer":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info(
                        "Loading SentenceTransformer model '%s' on device '%s'",
                        self.model_name,
                        self.device,
                    )
                    self._model = SentenceTransformer(
                        self.model_name, device=self.device
                    )
        return self._model

    @property
    def dimension(self) -> int:
        """Return vector dimensionality of the configured model."""
        dim = self._get_model().get_sentence_embedding_dimension()
        if dim is None:
            return len(self.embed_query("dimension probe"))
        return int(dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts with L2 normalization for cosine similarity."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string with L2 normalization."""
        model = self._get_model()
        vector = model.encode(
            query,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.tolist()


@lru_cache(maxsize=4)
def get_embedding_service(
    model_name: str, device: str = "cpu"
) -> SentenceTransformerEmbeddingService:
    """Return a cached SentenceTransformerEmbeddingService per model/device."""
    return SentenceTransformerEmbeddingService(model_name=model_name, device=device)
