"""Phase 5 & 6 tests for Gemini API client handling, grounded RAG chat, and citations."""

import json

from fastapi.testclient import TestClient
import httpx
import pymupdf
import pytest

from app.api.deps import get_llm_provider
from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.generation.llm_service import GeminiLLMService
from app.tests.conftest import RecordingTestLLMProvider


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(54, 54, 540, 750), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.mark.asyncio
async def test_gemini_service_success_and_error_handling() -> None:
    """GeminiLLMService formats payloads cleanly and raises clear errors on failures."""

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "test-secret-key"
        assert request.url.path == "/v1beta/models/gemini-3.5-flash-lite:generateContent"
        body = json.loads(request.content.decode("utf-8"))
        assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
        assert body["contents"][0]["role"] == "user"
        assert body["contents"][1]["role"] == "model"
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {"content": {"parts": [{"text": "Grounded Gemini answer."}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 42,
                    "candidatesTokenCount": 9,
                },
            },
        )

    gemini = GeminiLLMService(
        api_key="test-secret-key",
        default_model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(gemini_handler),
    )
    res = await gemini.generate(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Summarize"},
        ]
    )
    assert res.content == "Grounded Gemini answer."
    assert res.prompt_tokens == 42
    assert res.completion_tokens == 9

    # Missing key
    no_key = GeminiLLMService(api_key="")
    with pytest.raises(ExternalServiceError, match="GEMINI_API_KEY"):
        await no_key.generate([{"role": "user", "content": "Hi"}])

    # Auth error (403)
    bad_auth = GeminiLLMService(
        api_key="bad-key",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(403, json={"error": {"message": "API key invalid"}})
        ),
    )
    with pytest.raises(ExternalServiceError, match="rejected authentication"):
        await bad_auth.generate([{"role": "user", "content": "Hi"}])

    # Network failure
    def conn_error(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network unreachable")

    unreachable = GeminiLLMService(
        api_key="test-key",
        transport=httpx.MockTransport(conn_error),
    )
    with pytest.raises(ExternalServiceError, match="Unable to connect"):
        await unreachable.generate([{"role": "user", "content": "Hi"}])

    # Dependency returns GeminiLLMService
    provider = get_llm_provider(Settings(gemini_api_key="abc123"))
    assert isinstance(provider, GeminiLLMService)


def test_rag_chat_citations_history_and_untrusted_context(
    client: TestClient,
    llm_provider: RecordingTestLLMProvider,
) -> None:
    """Chat retrieves chunks, isolates untrusted text, preserves history, and cites pages."""
    pdf_bytes = _make_pdf(
        [
            "Multi-head self-attention allows the model to attend to information from different representation subspaces.",
            "The Transformer uses Adam optimizer with warmup steps.",
        ]
    )
    upload = client.post(
        "/api/documents/upload",
        files=[("files", ("attention.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload.status_code == 201
    doc_id = upload.json()["documents"][0]["id"]

    # Turn 1
    chat1 = client.post(
        "/api/chat",
        json={
            "message": "How does multi-head self-attention work?",
            "document_ids": [doc_id],
        },
    )
    assert chat1.status_code == 200
    payload1 = chat1.json()
    session_id = payload1["session_id"]
    assert payload1["insufficient_evidence"] is False
    assert len(payload1["citations"]) >= 1
    assert payload1["citations"][0]["document_name"] == "attention.pdf"
    assert payload1["citations"][0]["page_number"] == 1
    assert "self-attention" in payload1["citations"][0]["passage"].lower()

    # Verify untrusted context delimiters were sent to LLM
    sent_messages = llm_provider.calls[-1]
    assert "<<<UNTRUSTED_DOCUMENT_EXCERPT>>>" in sent_messages[-1]["content"]

    # Turn 2 follow-up includes previous conversation history
    llm_provider.next_response = "It uses the Adam optimizer [Document: attention.pdf, Page: 2]."
    chat2 = client.post(
        "/api/chat",
        json={
            "session_id": session_id,
            "message": "Which optimizer does it use?",
            "document_ids": [doc_id],
        },
    )
    assert chat2.status_code == 200
    turn2_messages = llm_provider.calls[-1]
    assert any(
        m["role"] == "user" and "multi-head self-attention" in m["content"]
        for m in turn2_messages
    )

    # Chat history endpoint reflects both turns and citations
    history = client.get(f"/api/chat/history?session_id={session_id}")
    assert history.status_code == 200
    hist_data = history.json()
    assert len(hist_data["sessions"]) == 1
    assert len(hist_data["messages"]) == 4
    assert len(hist_data["messages"][1]["citations"]) >= 1


def test_rag_chat_abstains_when_evidence_insufficient(client: TestClient) -> None:
    """When no documents or low-confidence chunks exist, chat abstains without hallucinating."""
    empty_resp = client.post(
        "/api/chat",
        json={"message": "What is the dataset size in paper X?"},
    )
    assert empty_resp.status_code == 200
    data = empty_resp.json()
    assert data["insufficient_evidence"] is True
    assert data["citations"] == []
    assert "do not contain enough information" in data["answer"]

    pdf_bytes = _make_pdf(["Unrelated topic about marine biology and coral reefs."])
    client.post(
        "/api/documents/upload",
        files=[("files", ("marine.pdf", pdf_bytes, "application/pdf"))],
    )
    low_conf = client.post(
        "/api/chat",
        json={
            "message": "What optimizer hyperparameters were used in quantum computing?",
            "retrieval": {"min_confidence_score": 0.99},
        },
    )
    assert low_conf.status_code == 200
    assert low_conf.json()["insufficient_evidence"] is True
    assert low_conf.json()["citations"] == []
