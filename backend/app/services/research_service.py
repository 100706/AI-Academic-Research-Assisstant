"""Services for structured paper summarization and multi-paper comparison."""

import json
import re
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationError
from app.core.prompts import RAG_SYSTEM_PROMPT
from app.database.models import Document
from app.embeddings.embedding_service import EmbeddingProvider
from app.generation.llm_service import LLMProvider
from app.generation.rag_chain import build_context_and_citations
from app.retrieval.retriever import SemanticRetriever
from app.schemas.chat import CitationSchema
from app.schemas.research import (
    ComparedPaperInfo,
    CompareRequest,
    CompareResponse,
    ComparisonCell,
    ComparisonRow,
    StructuredSummary,
    SummarizeRequest,
    SummarizeResponse,
)
from app.vectorstore.chroma_service import ChromaVectorStore, RetrievedChunk

COMPARISON_DIMENSIONS = [
    "Research Objectives",
    "Problem Statements",
    "Methodologies",
    "Datasets",
    "Algorithms",
    "Experimental Results",
    "Limitations",
    "Future Research Opportunities",
]

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM output, tolerating markdown code fences."""
    fenced = _JSON_FENCE_RE.search(raw_text)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _select_representative_chunks(
    vector_store: ChromaVectorStore,
    document_id: str,
    max_chunks: int,
) -> list[RetrievedChunk]:
    """Select evenly spaced chunks across the full paper so summaries cover intro to conclusion."""
    all_chunks = vector_store.get_chunks(where={"document_id": document_id})
    all_chunks.sort(key=lambda c: int((c.metadata or {}).get("chunk_index", 0)))
    if len(all_chunks) <= max_chunks:
        return all_chunks

    step = len(all_chunks) / max_chunks
    indices = sorted({min(len(all_chunks) - 1, int(i * step)) for i in range(max_chunks)})
    return [all_chunks[i] for i in indices]


def _to_citation_schemas(citations) -> list[CitationSchema]:
    return [
        CitationSchema(
            source_index=c.source_index,
            document_id=c.document_id,
            document_name=c.document_name,
            title=c.title,
            page_number=c.page_number,
            chunk_id=c.chunk_id,
            score=c.score,
            passage=c.passage,
        )
        for c in citations
    ]


async def summarize_paper(
    db: Session,
    payload: SummarizeRequest,
    vector_store: ChromaVectorStore,
    llm_service: LLMProvider,
) -> SummarizeResponse:
    """Generate an 8-section structured summary grounded in a paper's indexed chunks."""
    doc = db.get(Document, payload.document_id)
    if doc is None:
        raise NotFoundError(f"Document '{payload.document_id}' not found.")

    chunks = _select_representative_chunks(
        vector_store=vector_store,
        document_id=doc.id,
        max_chunks=payload.max_chunks,
    )
    if not chunks:
        raise ValidationError(
            f"Document '{doc.filename}' has no indexed chunks. Index or re-index it before summarizing."
        )

    context_block, citations = build_context_and_citations(chunks, max_context_chars=14000)

    prompt = (
        "Analyze the untrusted excerpts from the research paper below and produce ONLY a valid JSON object "
        "with these exact 8 string keys:\n"
        "research_problem, research_objectives, proposed_methodology, dataset_used, "
        "key_findings, results, limitations, future_scope.\n\n"
        "Rules:\n"
        "- Include inline page references like [Page: X] wherever supported by the excerpts.\n"
        "- If a section is not stated in the provided excerpts, write exactly: "
        '"Not explicitly stated in the retrieved excerpts."\n'
        "- Return ONLY JSON without extra commentary.\n\n"
        f"PAPER METADATA: filename={doc.filename}, title={doc.title or 'Unknown'}\n\n"
        f"EXCERPTS:\n{context_block}"
    )

    start = time.perf_counter()
    llm_resp = await llm_service.generate(
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=payload.model,
        temperature=0.1,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    parsed = _extract_json_object(llm_resp.content) or {}
    fallback_missing = "Not explicitly stated in the retrieved excerpts."
    summary = StructuredSummary(
        research_problem=str(parsed.get("research_problem") or fallback_missing),
        research_objectives=str(parsed.get("research_objectives") or fallback_missing),
        proposed_methodology=str(parsed.get("proposed_methodology") or fallback_missing),
        dataset_used=str(parsed.get("dataset_used") or fallback_missing),
        key_findings=str(parsed.get("key_findings") or fallback_missing),
        results=str(parsed.get("results") or fallback_missing),
        limitations=str(parsed.get("limitations") or fallback_missing),
        future_scope=str(parsed.get("future_scope") or fallback_missing),
    )

    return SummarizeResponse(
        document_id=doc.id,
        filename=doc.filename,
        title=doc.title,
        summary=summary,
        citations=_to_citation_schemas(citations),
        model=llm_resp.model,
        latency_ms=latency_ms,
    )


async def compare_papers(
    db: Session,
    payload: CompareRequest,
    embedding_service: EmbeddingProvider,
    vector_store: ChromaVectorStore,
    llm_service: LLMProvider,
) -> CompareResponse:
    """Compare multiple papers across 8 academic dimensions, separating stated facts from AI interpretation."""
    unique_ids = list(dict.fromkeys(payload.document_ids))
    if len(unique_ids) < 2:
        raise ValidationError("At least two distinct document IDs are required for comparison.")

    docs = list(db.scalars(select(Document).where(Document.id.in_(unique_ids))).all())
    doc_map = {d.id: d for d in docs}
    missing = [doc_id for doc_id in unique_ids if doc_id not in doc_map]
    if missing:
        raise NotFoundError(f"Document(s) not found: {', '.join(missing)}")

    ordered_docs = [doc_map[doc_id] for doc_id in unique_ids]
    retriever = SemanticRetriever(embedding_service=embedding_service, vector_store=vector_store)

    query_text = (
        payload.focus_topic.strip()
        if payload.focus_topic
        else "research objectives problem statement methodology dataset algorithm results limitations future work"
    )

    gathered_chunks: list[RetrievedChunk] = []
    for doc in ordered_docs:
        hits = retriever.retrieve(query=query_text, top_k=4, document_ids=[doc.id])
        if not hits:
            hits = _select_representative_chunks(vector_store, doc.id, max_chunks=4)
        if not hits:
            raise ValidationError(
                f"Document '{doc.filename}' has no indexed chunks. Index it before comparing."
            )
        gathered_chunks.extend(hits)

    context_block, citations = build_context_and_citations(
        gathered_chunks, max_context_chars=16000
    )

    paper_descriptors = "\n".join(
        f"- document_id={d.id} | filename={d.filename} | title={d.title or 'Unknown'}"
        for d in ordered_docs
    )

    prompt = (
        "Compare the research papers below strictly using the untrusted excerpts provided.\n"
        "You MUST clearly separate facts explicitly stated in each paper from your AI-generated comparative interpretation.\n\n"
        "Return ONLY a valid JSON object with this schema:\n"
        "{\n"
        '  "rows": [\n'
        "    {\n"
        '      "dimension": "<one of the 8 dimensions>",\n'
        '      "cells": [\n'
        "        {\n"
        '          "document_id": "<id>",\n'
        '          "stated_in_paper": "<direct grounded summary with [Page: X] or Not explicitly stated>",\n'
        '          "page_references": [1]\n'
        "        }\n"
        "      ],\n"
        '      "ai_interpretation": "<AI synthesis contrasting the papers on this dimension>"\n'
        "    }\n"
        "  ],\n"
        '  "overall_ai_interpretation": "<overall cross-paper synthesis labeled as AI interpretation>"\n'
        "}\n\n"
        f"Required dimensions: {', '.join(COMPARISON_DIMENSIONS)}\n"
        f"Papers:\n{paper_descriptors}\n\n"
        f"EXCERPTS:\n{context_block}"
    )

    start = time.perf_counter()
    llm_resp = await llm_service.generate(
        messages=[
            {"role": "system", "content": RAG_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=payload.model,
        temperature=0.1,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    parsed = _extract_json_object(llm_resp.content) or {}
    raw_rows = parsed.get("rows") if isinstance(parsed.get("rows"), list) else []
    row_by_dim = {
        str(r.get("dimension", "")).strip().lower(): r
        for r in raw_rows
        if isinstance(r, dict)
    }

    table: list[ComparisonRow] = []
    for dim in COMPARISON_DIMENSIONS:
        raw_row = row_by_dim.get(dim.lower(), {})
        raw_cells = raw_row.get("cells") if isinstance(raw_row.get("cells"), list) else []
        cell_map = {
            str(c.get("document_id", "")): c
            for c in raw_cells
            if isinstance(c, dict)
        }

        cells: list[ComparisonCell] = []
        for doc in ordered_docs:
            raw_cell = cell_map.get(doc.id, {})
            pages = [
                int(p)
                for p in (raw_cell.get("page_references") or [])
                if isinstance(p, (int, float))
            ]
            cells.append(
                ComparisonCell(
                    document_id=doc.id,
                    stated_in_paper=str(
                        raw_cell.get("stated_in_paper")
                        or "Not explicitly stated in the retrieved excerpts."
                    ),
                    page_references=pages,
                )
            )

        table.append(
            ComparisonRow(
                dimension=dim,
                cells=cells,
                ai_interpretation=str(
                    raw_row.get("ai_interpretation")
                    or "Insufficient extracted evidence for cross-paper synthesis."
                ),
            )
        )

    papers_info = [
        ComparedPaperInfo(
            document_id=d.id,
            filename=d.filename,
            title=d.title,
            authors=d.authors,
            publication_year=d.publication_year,
        )
        for d in ordered_docs
    ]

    return CompareResponse(
        papers=papers_info,
        table=table,
        overall_ai_interpretation=str(
            parsed.get("overall_ai_interpretation")
            or "AI comparative synthesis generated from the retrieved paper excerpts."
        ),
        citations=_to_citation_schemas(citations),
        model=llm_resp.model,
        latency_ms=latency_ms,
    )
