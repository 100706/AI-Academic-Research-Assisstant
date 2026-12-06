"""REST endpoints for grounded research chat and conversation history."""

from fastapi import APIRouter, Query, status

from app.api.deps import (
    DbSessionDep,
    EmbeddingDep,
    LLMDep,
    SettingsDep,
    VectorStoreDep,
)
from app.schemas.chat import ChatHistoryResponse, ChatRequest, ChatResponse
from app.services import chat_service

router = APIRouter(prefix="/chat", tags=["Research Chat"])


@router.post("", response_model=ChatResponse)
async def chat_with_papers(
    payload: ChatRequest,
    db: DbSessionDep,
    settings: SettingsDep,
    embedding_service: EmbeddingDep,
    vector_store: VectorStoreDep,
    llm_service: LLMDep,
) -> ChatResponse:
    """Ask a question grounded in uploaded research papers with source citations."""
    return await chat_service.ask_research_assistant(
        db=db,
        settings=settings,
        payload=payload,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )


@router.get("/history", response_model=ChatHistoryResponse)
def get_chat_history(
    db: DbSessionDep,
    session_id: str | None = Query(default=None),
) -> ChatHistoryResponse:
    """List saved research chat sessions and messages for the selected session."""
    return chat_service.get_chat_history(db=db, session_id=session_id)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat_session(session_id: str, db: DbSessionDep) -> None:
    """Delete a chat session and all its persisted messages."""
    chat_service.delete_chat_session(db=db, session_id=session_id)
