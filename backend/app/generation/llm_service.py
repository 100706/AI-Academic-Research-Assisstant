"""Google Gemini LLM inference service with graceful error handling."""

from dataclasses import dataclass
import time
from typing import Any, Protocol

import httpx

from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM completion result."""

    content: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProvider(Protocol):
    """Protocol for chat-completion LLM backends."""

    async def generate(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a response from chat messages."""


class GeminiLLMService:
    """Async client for Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str | None,
        default_model: str = "gemini-3.5-flash-lite",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: int = 120,
        default_temperature: float = 0.1,
        default_max_tokens: int = 2048,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.default_model = default_model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout_seconds, connect=10.0),
            transport=self._transport,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to Gemini generateContent."""
        if not self.api_key:
            raise ExternalServiceError(
                "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY to your .env file and restart the backend."
            )

        target_model = model or self.default_model
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            text = (msg.get("content") or "").strip()
            if not text:
                continue
            if role == "system":
                system_parts.append({"text": text})
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        if not contents:
            raise ExternalServiceError(
                "Cannot invoke Gemini with empty conversation contents."
            )

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": (
                    self.default_temperature if temperature is None else temperature
                ),
                "maxOutputTokens": (
                    self.default_max_tokens if max_tokens is None else max_tokens
                ),
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        start = time.perf_counter()
        endpoint = f"{self.base_url}/models/{target_model}:generateContent"
        try:
            async with self._client() as client:
                resp = await client.post(
                    endpoint,
                    headers={"x-goog-api-key": self.api_key},
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise ExternalServiceError(
                f"Gemini API timed out after {self.timeout_seconds}s for model '{target_model}'."
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(
                "Unable to connect to the Gemini API. Check network access and GEMINI_BASE_URL."
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        if resp.status_code in (401, 403):
            raise ExternalServiceError(
                "Gemini API rejected authentication. Verify GEMINI_API_KEY in .env."
            )
        if resp.status_code == 404:
            detail = ""
            try:
                detail = resp.json().get("error", {}).get("message", "")
            except Exception:
                detail = ""
            raise ExternalServiceError(
                f"Gemini model '{target_model}' is unavailable: {detail or 'Check GEMINI_MODEL in .env.'}"
            )
        if resp.status_code == 429:
            raise ExternalServiceError(
                "Gemini API rate limit or quota exceeded. Please wait and retry."
            )
        if resp.status_code >= 400:
            detail = ""
            try:
                detail = resp.json().get("error", {}).get("message", "")
            except Exception:
                detail = resp.text[:300]
            raise ExternalServiceError(
                f"Gemini API inference failed (HTTP {resp.status_code}): {detail or 'unknown error'}"
            )

        data = resp.json()
        candidates = data.get("candidates") or []
        parts = (
            (candidates[0].get("content") or {}).get("parts") or []
            if candidates
            else []
        )
        content = "\n".join(
            p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")
        ).strip()
        if not content:
            raise ExternalServiceError(
                f"Gemini model '{target_model}' returned an empty response."
            )

        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            content=content,
            model=data.get("modelVersion") or target_model,
            latency_ms=elapsed_ms,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
        )
