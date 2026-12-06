"""Semantic, hybrid BM25+vector, MMR, multi-query, and reranked retrieval pipeline."""

from collections import Counter
import math
import re
from typing import Any

from app.embeddings.embedding_service import EmbeddingProvider
from app.generation.llm_service import LLMProvider
from app.retrieval.query_transformer import generate_multi_queries, rewrite_query
from app.retrieval.reranker import CrossEncoderReranker, compress_chunks
from app.vectorstore.chroma_service import ChromaVectorStore, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vec_b)) or 1.0
    return dot / (norm_a * norm_b)


def build_where_filter(
    document_ids: list[str] | None = None,
    collection_id: str | None = None,
    publication_year: int | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter from optional query constraints."""
    clauses: list[dict[str, Any]] = []

    if document_ids:
        if len(document_ids) == 1:
            clauses.append({"document_id": document_ids[0]})
        else:
            clauses.append({"document_id": {"$in": document_ids}})

    if collection_id:
        clauses.append({"collection_id": collection_id})

    if publication_year is not None:
        clauses.append({"publication_year": publication_year})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class BM25Scorer:
    """Okapi BM25 lexical scorer over candidate document chunks."""

    def __init__(self, chunks: list[RetrievedChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(c.text) for c in chunks]
        self.doc_freqs: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            self.doc_freqs.update(set(tokens))
        self.n_docs = len(chunks)
        self.avg_dl = (
            sum(len(t) for t in self.doc_tokens) / self.n_docs if self.n_docs else 1.0
        )

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Rank chunks using BM25 lexical relevance."""
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk, tokens in zip(self.chunks, self.doc_tokens):
            if not tokens:
                continue
            tf_counts = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for term in q_tokens:
                df = self.doc_freqs.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                tf = tf_counts[term]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, chunk))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        max_score = scored[0][0] or 1.0
        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=round(raw_score / max_score, 4),
                metadata=chunk.metadata,
            )
            for raw_score, chunk in scored[:top_k]
        ]


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    top_k: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}

    for results in ranked_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            prev = best_chunk.get(chunk.chunk_id)
            if prev is None or chunk.score > prev.score:
                best_chunk[chunk.chunk_id] = chunk

    if not scores:
        return []

    max_rrf = max(scores.values()) or 1.0
    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in ordered_ids[:top_k]:
        orig = best_chunk[cid]
        # Preserve strong semantic signal while reflecting multi-list agreement
        blended = round(0.5 * (scores[cid] / max_rrf) + 0.5 * orig.score, 4)
        fused.append(
            RetrievedChunk(
                chunk_id=orig.chunk_id,
                text=orig.text,
                score=blended,
                metadata=orig.metadata,
            )
        )
    return fused


def mmr_select(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    candidate_embeddings: list[list[float]],
    top_k: int,
    lambda_mult: float = 0.65,
) -> list[RetrievedChunk]:
    """Select diverse chunks via Maximal Marginal Relevance (MMR)."""
    if len(candidates) <= top_k:
        return candidates

    selected_indices: list[int] = []
    remaining = list(range(len(candidates)))
    query_sims = [_cosine_similarity(query_embedding, emb) for emb in candidate_embeddings]

    while remaining and len(selected_indices) < top_k:
        best_idx = remaining[0]
        best_mmr = -1e9
        for idx in remaining:
            rel = query_sims[idx]
            if not selected_indices:
                div_penalty = 0.0
            else:
                div_penalty = max(
                    _cosine_similarity(candidate_embeddings[idx], candidate_embeddings[sel])
                    for sel in selected_indices
                )
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * div_penalty
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [candidates[idx] for idx in selected_indices]


class SemanticRetriever:
    """Dense vector similarity retriever backed by SentenceTransformers and ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingProvider,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        collection_id: str | None = None,
        publication_year: int | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k semantically relevant chunks matching metadata filters."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        query_vec = self.embedding_service.embed_query(cleaned_query)
        where = build_where_filter(
            document_ids=document_ids,
            collection_id=collection_id,
            publication_year=publication_year,
        )
        results = self.vector_store.query(
            query_embedding=query_vec,
            top_k=top_k,
            where=where,
        )
        if min_score > 0.0:
            results = [item for item in results if item.score >= min_score]
        return results


class AdvancedRetrievalPipeline:
    """Configurable retrieval orchestrator supporting hybrid, MMR, multi-query, rewrite, rerank, and compression."""

    def __init__(
        self,
        embedding_service: EmbeddingProvider,
        vector_store: ChromaVectorStore,
        llm_service: LLMProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.semantic = SemanticRetriever(embedding_service, vector_store)
        self.llm_service = llm_service
        self.reranker = reranker

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        collection_id: str | None = None,
        publication_year: int | None = None,
        use_query_rewrite: bool = False,
        use_multi_query: bool = False,
        use_hybrid: bool = False,
        use_mmr: bool = False,
        use_reranker: bool = False,
        use_context_compression: bool = False,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Execute configured retrieval pipeline and return chunks plus execution metadata."""
        effective_query = query.strip()
        applied_steps: list[str] = []

        if use_query_rewrite:
            effective_query = await rewrite_query(
                effective_query,
                llm_service=self.llm_service,
                conversation_history=conversation_history,
            )
            applied_steps.append("query_rewrite")

        queries = [effective_query]
        if use_multi_query:
            queries = await generate_multi_queries(
                effective_query,
                num_queries=3,
                llm_service=self.llm_service,
            )
            applied_steps.append("multi_query")

        fetch_k = max(top_k * 3, 12) if (use_mmr or use_reranker or use_hybrid) else top_k
        where = build_where_filter(
            document_ids=document_ids,
            collection_id=collection_id,
            publication_year=publication_year,
        )

        ranked_lists: list[list[RetrievedChunk]] = []
        for q in queries:
            vec_hits = self.semantic.retrieve(
                query=q,
                top_k=fetch_k,
                document_ids=document_ids,
                collection_id=collection_id,
                publication_year=publication_year,
            )
            if vec_hits:
                ranked_lists.append(vec_hits)

        if use_hybrid:
            corpus_chunks = self.vector_store.get_chunks(where=where)
            bm25 = BM25Scorer(corpus_chunks)
            for q in queries:
                lex_hits = bm25.search(q, top_k=fetch_k)
                if lex_hits:
                    ranked_lists.append(lex_hits)
            applied_steps.append("hybrid_bm25")

        if not ranked_lists:
            return [], {
                "effective_query": effective_query,
                "queries": queries,
                "applied_steps": applied_steps,
                "retrieved": 0,
            }

        if len(ranked_lists) == 1:
            candidates = ranked_lists[0][:fetch_k]
        else:
            candidates = reciprocal_rank_fusion(ranked_lists, top_k=fetch_k)

        if use_mmr and len(candidates) > top_k:
            q_vec = self.embedding_service.embed_query(effective_query)
            cand_vecs = self.embedding_service.embed_documents([c.text for c in candidates])
            mmr_pool_k = top_k * 2 if use_reranker else top_k
            candidates = mmr_select(
                query_embedding=q_vec,
                candidates=candidates,
                candidate_embeddings=cand_vecs,
                top_k=mmr_pool_k,
            )
            applied_steps.append("mmr")

        if use_reranker and self.reranker is not None and candidates:
            candidates = self.reranker.rerank(
                query=effective_query,
                chunks=candidates,
                top_k=top_k,
            )
            applied_steps.append("cross_encoder_rerank")
        else:
            candidates = candidates[:top_k]

        if use_context_compression and candidates:
            candidates = compress_chunks(query=effective_query, chunks=candidates)
            applied_steps.append("context_compression")

        return candidates, {
            "effective_query": effective_query,
            "queries": queries,
            "applied_steps": applied_steps or ["semantic"],
            "retrieved": len(candidates),
        }
