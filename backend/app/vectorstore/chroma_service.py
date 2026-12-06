"""ChromaDB persistent vector store integration."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.logging import get_logger
from app.ingestion.chunker import DocumentChunk

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk retrieved from the vector store with similarity score and metadata."""

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any]


class ChromaVectorStore:
    """Manages persistent embeddings and metadata in ChromaDB."""

    def __init__(self, persist_directory: Path, collection_name: str) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> int:
        """Insert or update chunks and their dense vectors in ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match.")

        batch_size = 128
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[c.metadata for c in batch_chunks],
            )
        return len(chunks)

    def delete_document_chunks(self, document_id: str) -> None:
        """Remove all vector entries belonging to a document."""
        self._collection.delete(where={"document_id": document_id})

    def update_document_collection(
        self, document_id: str, collection_id: str | None
    ) -> None:
        """Synchronize collection_id metadata across all chunks of a document."""
        existing = self._collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        ids = existing.get("ids") or []
        metadatas = existing.get("metadatas") or []
        if not ids:
            return

        updated_metadatas: list[dict[str, Any]] = []
        for meta in metadatas:
            new_meta = dict(meta or {})
            if collection_id is None:
                new_meta.pop("collection_id", None)
            else:
                new_meta["collection_id"] = collection_id
            updated_metadatas.append(new_meta)

        self._collection.update(ids=ids, metadatas=updated_metadatas)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Execute cosine-similarity nearest-neighbor retrieval."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(max(top_k, 1), total)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine distance = 1 - cosine_similarity in [0, 2]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    score=round(similarity, 4),
                    metadata=dict(meta or {}),
                )
            )
        return retrieved

    def get_chunks(
        self, where: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]:
        """Return stored chunks matching an optional metadata filter."""
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        results = self._collection.get(**kwargs)
        ids = results.get("ids") or []
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []

        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                score=1.0,
                metadata=dict(meta or {}),
            )
            for chunk_id, text, meta in zip(ids, docs, metas)
        ]

    def count(self) -> int:
        """Return total number of indexed chunks in the collection."""
        return int(self._collection.count())


@lru_cache(maxsize=8)
def get_vector_store(persist_directory: str, collection_name: str) -> ChromaVectorStore:
    """Return a cached ChromaVectorStore instance per directory and collection."""
    return ChromaVectorStore(
        persist_directory=Path(persist_directory),
        collection_name=collection_name,
    )
