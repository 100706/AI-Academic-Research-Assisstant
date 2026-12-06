"""RAG evaluation module measuring retrieval quality, faithfulness, and latency."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.database.models import EvaluationRun
from app.embeddings.embedding_service import EmbeddingProvider
from app.generation.llm_service import LLMProvider
from app.generation.rag_chain import INSUFFICIENT_EVIDENCE_MESSAGE, ResearchRAGChain
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_loader import load_pdf
from app.retrieval.reranker import get_reranker
from app.retrieval.retriever import AdvancedRetrievalPipeline
from app.schemas.evaluation import (
    EvaluationMetricsSummary,
    EvaluationQuestionResult,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from app.vectorstore.chroma_service import ChromaVectorStore, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "using", "based", "which", "have", "has", "can", "their", "they",
    "about", "what", "how", "why", "when", "where", "does", "between",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(0.0, min(1.0, dot / (na * nb)))


def compute_context_precision(
    retrieved: list[RetrievedChunk],
    expected_source_file: str,
    supporting_facts: list[str],
) -> float:
    """Measure average precision@k across retrieved chunks relative to supporting facts & source."""
    if not retrieved:
        return 0.0
    fact_tokens = _content_tokens(" ".join(supporting_facts))
    relevant_hits = 0
    precisions: list[float] = []
    for rank, chunk in enumerate(retrieved, start=1):
        filename = str((chunk.metadata or {}).get("filename", ""))
        chunk_tokens = _content_tokens(chunk.text)
        token_overlap = (
            len(fact_tokens & chunk_tokens) / max(len(fact_tokens), 1)
            if fact_tokens
            else 0.0
        )
        is_relevant = (filename == expected_source_file and token_overlap >= 0.25) or (
            token_overlap >= 0.45
        )
        if is_relevant:
            relevant_hits += 1
            precisions.append(relevant_hits / rank)
    return round(sum(precisions) / relevant_hits, 4) if relevant_hits else 0.0


def compute_context_recall(
    retrieved: list[RetrievedChunk],
    supporting_facts: list[str],
) -> float:
    """Measure fraction of expected supporting facts covered by the retrieved chunks."""
    if not supporting_facts:
        return 1.0
    if not retrieved:
        return 0.0
    combined_tokens = _content_tokens(" ".join(c.text for c in retrieved))
    covered = 0
    for fact in supporting_facts:
        f_tokens = _content_tokens(fact)
        if not f_tokens:
            covered += 1
            continue
        ratio = len(f_tokens & combined_tokens) / len(f_tokens)
        if ratio >= 0.5:
            covered += 1
    return round(covered / len(supporting_facts), 4)


def compute_faithfulness(
    answer: str,
    retrieved: list[RetrievedChunk],
) -> float:
    """Measure fraction of answer sentences grounded in retrieved context tokens."""
    cleaned = answer.strip()
    if not cleaned:
        return 0.0
    if INSUFFICIENT_EVIDENCE_MESSAGE.lower() in cleaned.lower():
        return 1.0 if not retrieved else 0.5
    if not retrieved:
        return 0.0

    context_tokens = _content_tokens(" ".join(c.text for c in retrieved))
    sentences = [s.strip() for s in _SENTENCE_RE.split(cleaned) if s.strip()]
    if not sentences:
        return 0.0

    grounded = 0
    for sent in sentences:
        # Strip inline citation tags before checking claim grounding
        bare = re.sub(r"\[Document:.*?\]", "", sent)
        s_tokens = _content_tokens(bare)
        if not s_tokens:
            grounded += 1
            continue
        overlap = len(s_tokens & context_tokens) / len(s_tokens)
        if overlap >= 0.4:
            grounded += 1
    return round(grounded / len(sentences), 4)


def compute_answer_relevance(
    question: str,
    expected_answer: str,
    generated_answer: str,
    embedding_service: EmbeddingProvider,
) -> float:
    """Measure semantic alignment between generated answer, question, and reference answer."""
    if not generated_answer.strip():
        return 0.0
    vecs = embedding_service.embed_documents([question, expected_answer, generated_answer])
    q_sim = _cosine(vecs[0], vecs[2])
    ref_sim = _cosine(vecs[1], vecs[2])
    return round(0.4 * q_sim + 0.6 * ref_sim, 4)


@dataclass(frozen=True)
class BenchmarkSample:
    """One evaluation benchmark test case."""

    question: str
    expected_answer: str
    source_file: str
    supporting_facts: list[str]


def load_benchmark_dataset(dataset_path: Path) -> tuple[str, list[BenchmarkSample]]:
    """Load evaluation questions and reference ground truth from JSON."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = [
        BenchmarkSample(
            question=item["question"],
            expected_answer=item["expected_answer"],
            source_file=item["source_file"],
            supporting_facts=list(item.get("supporting_facts") or []),
        )
        for item in raw.get("samples", [])
    ]
    return str(raw.get("dataset_name", "researchmate_benchmark")), samples


async def run_evaluation(
    db: Session,
    settings: Settings,
    payload: EvaluationRunRequest,
    embedding_service: EmbeddingProvider,
    llm_service: LLMProvider,
    dataset_path: Path | None = None,
    sample_papers_dir: Path | None = None,
) -> EvaluationRunResponse:
    """Execute a live RAG evaluation benchmark over sample academic PDFs and persist results."""
    base_dir = Path(__file__).resolve().parent
    resolved_dataset = dataset_path or (base_dir / "benchmark_dataset.json")
    resolved_papers_dir = sample_papers_dir or (
        base_dir.parent.parent.parent / "sample_papers"
    )

    dataset_name, samples = load_benchmark_dataset(resolved_dataset)

    # Index sample papers into an isolated benchmark Chroma collection so evaluation
    # never pollutes the user's primary research collection.
    eval_store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_dir / "eval_benchmark",
        collection_name="eval_benchmark_papers",
    )

    pdf_files = sorted(resolved_papers_dir.glob("*.pdf"))
    for pdf_path in pdf_files:
        doc_id = f"eval-{pdf_path.stem}"
        extracted = load_pdf(pdf_path)
        chunks = chunk_pages(
            document_id=doc_id,
            filename=pdf_path.name,
            pages=extracted.pages,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if chunks:
            embeddings = embedding_service.embed_documents([c.text for c in chunks])
            eval_store.delete_document_chunks(doc_id)
            eval_store.upsert_chunks(chunks, embeddings)

    reranker = (
        get_reranker(settings.reranker_model, settings.embedding_device)
        if payload.use_reranker
        else None
    )
    pipeline = AdvancedRetrievalPipeline(
        embedding_service=embedding_service,
        vector_store=eval_store,
        llm_service=None,  # keep query rewrite deterministic during eval
        reranker=reranker,
    )
    rag_chain = ResearchRAGChain(llm_service=llm_service)

    results: list[EvaluationQuestionResult] = []
    llm_mode = "gemini"
    model_used = payload.model or settings.gemini_model

    for sample in samples:
        ret_start = time.perf_counter()
        retrieved, _ = await pipeline.retrieve(
            query=sample.question,
            top_k=payload.top_k,
            use_hybrid=payload.use_hybrid,
            use_mmr=payload.use_mmr,
            use_reranker=payload.use_reranker,
        )
        ret_ms = round((time.perf_counter() - ret_start) * 1000, 2)

        resp_start = time.perf_counter()
        try:
            rag_out = await rag_chain.answer_question(
                question=sample.question,
                chunks=retrieved,
                retrieval_latency_ms=ret_ms,
                model=payload.model,
            )
            generated_answer = rag_out.answer
            if rag_out.model:
                model_used = rag_out.model
        except ExternalServiceError:
            # Extractive fallback when Gemini API key is not configured or unreachable so
            # retrieval and grounding evaluation remain executable and honestly labeled.
            llm_mode = "extractive_fallback (gemini_unavailable)"
            generated_answer = (
                " ".join(c.text for c in retrieved[:2])
                if retrieved
                else INSUFFICIENT_EVIDENCE_MESSAGE
            )
        resp_ms = round((time.perf_counter() - resp_start) * 1000, 2)

        precision = compute_context_precision(
            retrieved, sample.source_file, sample.supporting_facts
        )
        recall = compute_context_recall(retrieved, sample.supporting_facts)
        faithfulness = compute_faithfulness(generated_answer, retrieved)
        relevance = compute_answer_relevance(
            sample.question,
            sample.expected_answer,
            generated_answer,
            embedding_service,
        )

        results.append(
            EvaluationQuestionResult(
                question=sample.question,
                expected_answer=sample.expected_answer,
                generated_answer=generated_answer,
                retrieved_sources=[
                    f"{(c.metadata or {}).get('filename', 'unknown')}#p{(c.metadata or {}).get('page_number', '?')}"
                    for c in retrieved
                ],
                context_precision=precision,
                context_recall=recall,
                answer_relevance=relevance,
                faithfulness=faithfulness,
                retrieval_latency_ms=ret_ms,
                response_latency_ms=resp_ms,
            )
        )

    n = max(len(results), 1)
    summary = EvaluationMetricsSummary(
        context_precision=round(sum(r.context_precision for r in results) / n, 4),
        context_recall=round(sum(r.context_recall for r in results) / n, 4),
        answer_relevance=round(sum(r.answer_relevance for r in results) / n, 4),
        faithfulness=round(sum(r.faithfulness for r in results) / n, 4),
        avg_retrieval_latency_ms=round(
            sum(r.retrieval_latency_ms for r in results) / n, 2
        ),
        avg_response_latency_ms=round(
            sum(r.response_latency_ms for r in results) / n, 2
        ),
        total_questions=len(results),
        llm_mode=llm_mode,
    )

    run_record = EvaluationRun(
        dataset_name=dataset_name,
        model_name=model_used,
        embedding_model=getattr(embedding_service, "model_name", settings.embedding_model),
        metrics_json=summary.model_dump_json(),
        details_json=json.dumps([r.model_dump() for r in results]),
    )
    db.add(run_record)
    db.commit()
    db.refresh(run_record)

    return EvaluationRunResponse(
        id=run_record.id,
        dataset_name=run_record.dataset_name,
        model_name=run_record.model_name,
        embedding_model=run_record.embedding_model,
        metrics=summary,
        details=results,
        created_at=run_record.created_at,
    )


def list_evaluation_results(db: Session, limit: int = 20) -> list[EvaluationRunResponse]:
    """Return persisted evaluation runs ordered newest first."""
    rows = list(
        db.scalars(
            select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)
        ).all()
    )
    responses: list[EvaluationRunResponse] = []
    for row in rows:
        metrics = EvaluationMetricsSummary(**json.loads(row.metrics_json))
        details = [EvaluationQuestionResult(**d) for d in json.loads(row.details_json)]
        responses.append(
            EvaluationRunResponse(
                id=row.id,
                dataset_name=row.dataset_name,
                model_name=row.model_name,
                embedding_model=row.embedding_model,
                metrics=metrics,
                details=details,
                created_at=row.created_at,
            )
        )
    return responses
