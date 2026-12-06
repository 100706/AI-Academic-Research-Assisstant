"""Conversational RAG service managing sessions, retrieval, generation, and citations."""

import json
import time
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.database.models import ChatMessage, ChatSession, Collection, Document
from app.embeddings.embedding_service import EmbeddingProvider
from app.generation.llm_service import LLMProvider
from app.generation.rag_chain import ResearchRAGChain
from app.retrieval.reranker import get_reranker
from app.retrieval.retriever import AdvancedRetrievalPipeline
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatMessageSchema,
    ChatRequest,
    ChatResponse,
    ChatSessionSummary,
    CitationSchema,
)
from app.vectorstore.chroma_service import ChromaVectorStore


def _parse_citations(raw: str | None) -> list[CitationSchema]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
        return [CitationSchema(**item) for item in items]
    except Exception:
        return []


async def ask_research_assistant(
    db: Session,
    settings: Settings,
    payload: ChatRequest,
    embedding_service: EmbeddingProvider,
    vector_store: ChromaVectorStore,
    llm_service: LLMProvider,
) -> ChatResponse:
    """Execute a grounded RAG turn, persist conversation history, and return citations."""
    # Validate scope filters if specified
    if payload.collection_id is not None:
        if db.get(Collection, payload.collection_id) is None:
            raise NotFoundError(f"Collection '{payload.collection_id}' not found.")

    if payload.document_ids:
        found_ids = set(
            db.scalars(select(Document.id).where(Document.id.in_(payload.document_ids))).all()
        )
        missing = [doc_id for doc_id in payload.document_ids if doc_id not in found_ids]
        if missing:
            raise NotFoundError(f"Document(s) not found: {', '.join(missing)}")

    # Load or create chat session
    if payload.session_id:
        session = db.get(ChatSession, payload.session_id)
        if session is None:
            raise NotFoundError(f"Chat session '{payload.session_id}' not found.")
    else:
        title_snippet = payload.message.strip().splitlines()[0][:80]
        session = ChatSession(
            title=title_snippet or "Research Chat",
            collection_id=payload.collection_id,
        )
        db.add(session)
        db.flush()

    history_rows = list(
        db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.created_at.asc())
        ).all()
    )
    history_turns = [{"role": row.role, "content": row.content} for row in history_rows]

    top_k = payload.retrieval.top_k or settings.default_top_k

    # Retrieve relevant chunks using configured basic or advanced RAG pipeline
    ret_start = time.perf_counter()
    reranker = (
        get_reranker(settings.reranker_model, settings.embedding_device)
        if (payload.retrieval.use_reranker or settings.enable_reranking)
        else None
    )
    pipeline = AdvancedRetrievalPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
        reranker=reranker,
    )
    chunks, retrieval_meta = await pipeline.retrieve(
        query=payload.message,
        top_k=top_k,
        document_ids=payload.document_ids,
        collection_id=payload.collection_id,
        publication_year=payload.retrieval.publication_year,
        use_query_rewrite=payload.retrieval.use_query_rewrite,
        use_multi_query=payload.retrieval.use_multi_query,
        use_hybrid=payload.retrieval.use_hybrid,
        use_mmr=payload.retrieval.use_mmr,
        use_reranker=payload.retrieval.use_reranker or settings.enable_reranking,
        use_context_compression=payload.retrieval.use_context_compression,
        conversation_history=history_turns,
    )
    retrieval_latency_ms = round((time.perf_counter() - ret_start) * 1000, 2)

    retrieval_meta["top_k"] = top_k
    chain = ResearchRAGChain(llm_service=llm_service)
    rag_result = await chain.answer_question(
        question=payload.message,
        chunks=chunks,
        retrieval_latency_ms=retrieval_latency_ms,
        conversation_history=history_turns,
        model=payload.model,
        min_confidence_score=payload.retrieval.min_confidence_score,
        retrieval_metadata=retrieval_meta,
    )

    citations_payload = [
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
        for c in rag_result.citations
    ]

    user_msg = ChatMessage(
        session_id=session.id,
        role="user",
        content=payload.message.strip(),
    )
    assistant_msg = ChatMessage(
        session_id=session.id,
        role="assistant",
        content=rag_result.answer,
        citations_json=json.dumps([c.model_dump() for c in citations_payload]),
        retrieval_config_json=json.dumps(rag_result.retrieval_metadata),
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return ChatResponse(
        session_id=session.id,
        message_id=assistant_msg.id,
        answer=rag_result.answer,
        citations=citations_payload,
        insufficient_evidence=rag_result.insufficient_evidence,
        model=rag_result.model,
        retrieval_latency_ms=rag_result.retrieval_latency_ms,
        generation_latency_ms=rag_result.generation_latency_ms,
        retrieval_metadata=rag_result.retrieval_metadata,
    )


def get_chat_history(
    db: Session,
    session_id: str | None = None,
) -> ChatHistoryResponse:
    """Return all chat sessions and optionally the messages for a given session."""
    stmt = (
        select(ChatSession, func.count(ChatMessage.id))
        .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
        .group_by(ChatSession.id)
        .order_by(ChatSession.updated_at.desc())
    )
    rows = db.execute(stmt).all()
    sessions = [
        ChatSessionSummary(
            id=sess.id,
            title=sess.title,
            collection_id=sess.collection_id,
            message_count=int(cnt),
            created_at=sess.created_at,
            updated_at=sess.updated_at,
        )
        for sess, cnt in rows
    ]

    active_id = session_id or (sessions[0].id if sessions else None)
    messages: list[ChatMessageSchema] = []
    if active_id:
        if session_id and db.get(ChatSession, session_id) is None:
            raise NotFoundError(f"Chat session '{session_id}' not found.")
        msg_rows = list(
            db.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == active_id)
                .order_by(ChatMessage.created_at.asc())
            ).all()
        )
        messages = [
            ChatMessageSchema(
                id=m.id,
                role=m.role,
                content=m.content,
                citations=_parse_citations(m.citations_json),
                created_at=m.created_at,
            )
            for m in msg_rows
        ]

    return ChatHistoryResponse(
        sessions=sessions,
        active_session_id=active_id,
        messages=messages,
    )


def delete_chat_session(db: Session, session_id: str) -> None:
    """Delete a chat session and its messages."""
    session = db.get(ChatSession, session_id)
    if session is None:
        raise NotFoundError(f"Chat session '{session_id}' not found.")
    db.delete(session)
    db.commit()
