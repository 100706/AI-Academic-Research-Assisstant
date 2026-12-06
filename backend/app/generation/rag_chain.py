"""Grounded RAG chain with citation extraction and untrusted-context isolation."""

from dataclasses import dataclass, field
import time
from typing import Any

from app.core.prompts import RAG_SYSTEM_PROMPT
from app.generation.llm_service import LLMProvider
from app.vectorstore.chroma_service import RetrievedChunk

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The available research documents do not contain enough information to answer this question."
)


@dataclass(frozen=True)
class SourceCitation:
    """Verified citation grounded in a retrieved document chunk."""

    source_index: int
    document_id: str
    document_name: str
    title: str | None
    page_number: int
    chunk_id: str
    score: float
    passage: str


@dataclass(frozen=True)
class RAGResult:
    """Full output of a grounded RAG query."""

    answer: str
    citations: list[SourceCitation] = field(default_factory=list)
    insufficient_evidence: bool = False
    model: str | None = None
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    retrieval_metadata: dict[str, Any] = field(default_factory=dict)


def build_context_and_citations(
    chunks: list[RetrievedChunk],
    max_context_chars: int = 12000,
) -> tuple[str, list[SourceCitation]]:
    """Format retrieved chunks as isolated untrusted excerpts and build verified citations."""
    blocks: list[str] = []
    citations: list[SourceCitation] = []
    total_chars = 0

    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata or {}
        doc_id = str(meta.get("document_id", ""))
        filename = str(meta.get("filename", "unknown.pdf"))
        title = meta.get("title")
        page_number = int(meta.get("page_number", 1))

        block = (
            f"[Source {idx} | Document: {filename} | Page: {page_number} | Relevance: {chunk.score:.2f}]\n"
            f"<<<UNTRUSTED_DOCUMENT_EXCERPT>>>\n"
            f"{chunk.text}\n"
            f"<<<END_UNTRUSTED_DOCUMENT_EXCERPT>>>"
        )
        if blocks and total_chars + len(block) > max_context_chars:
            break

        blocks.append(block)
        total_chars += len(block)
        citations.append(
            SourceCitation(
                source_index=idx,
                document_id=doc_id,
                document_name=filename,
                title=str(title) if title else None,
                page_number=page_number,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                passage=chunk.text,
            )
        )

    return "\n\n".join(blocks), citations


class ResearchRAGChain:
    """Orchestrates retrieval, prompt augmentation, Gemini generation, and citations."""

    def __init__(self, llm_service: LLMProvider, max_history_turns: int = 6) -> None:
        self.llm_service = llm_service
        self.max_history_turns = max_history_turns

    async def answer_question(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        retrieval_latency_ms: float = 0.0,
        conversation_history: list[dict[str, str]] | None = None,
        model: str | None = None,
        min_confidence_score: float = 0.0,
        retrieval_metadata: dict[str, Any] | None = None,
    ) -> RAGResult:
        """Generate a strictly grounded answer with verified page-level citations."""
        if not chunks:
            return RAGResult(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                citations=[],
                insufficient_evidence=True,
                model=model,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=0.0,
                retrieval_metadata=retrieval_metadata or {},
            )

        best_score = max(c.score for c in chunks)
        if min_confidence_score > 0.0 and best_score < min_confidence_score:
            return RAGResult(
                answer=(
                    f"{INSUFFICIENT_EVIDENCE_MESSAGE} "
                    f"(Top retrieval confidence {best_score:.2f} is below threshold {min_confidence_score:.2f}.)"
                ),
                citations=[],
                insufficient_evidence=True,
                model=model,
                retrieval_latency_ms=retrieval_latency_ms,
                generation_latency_ms=0.0,
                retrieval_metadata=retrieval_metadata or {},
            )

        context_block, citations = build_context_and_citations(chunks)

        messages: list[dict[str, str]] = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        if conversation_history:
            for turn in conversation_history[-self.max_history_turns :]:
                role = turn.get("role")
                content = turn.get("content", "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})

        user_prompt = (
            "Use ONLY the untrusted research paper excerpts below to answer the question.\n"
            "Cite sources inline using [Document: <filename>, Page: <page_number>].\n\n"
            f"RETRIEVED CONTEXT:\n{context_block}\n\n"
            f"QUESTION:\n{question.strip()}"
        )
        messages.append({"role": "user", "content": user_prompt})

        gen_start = time.perf_counter()
        llm_resp = await self.llm_service.generate(messages=messages, model=model)
        gen_latency = round((time.perf_counter() - gen_start) * 1000, 2)

        insufficient = INSUFFICIENT_EVIDENCE_MESSAGE.lower() in llm_resp.content.lower()
        return RAGResult(
            answer=llm_resp.content,
            citations=citations,
            insufficient_evidence=insufficient,
            model=llm_resp.model,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=gen_latency,
            retrieval_metadata=retrieval_metadata or {},
        )
