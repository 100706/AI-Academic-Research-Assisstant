"""Query rewriting and multi-query generation for improved academic retrieval."""

import re

from app.core.logging import get_logger
from app.generation.llm_service import LLMProvider

logger = get_logger(__name__)

_ACRONYM_EXPANSIONS = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "llms": "large language models",
    "nlp": "natural language processing",
    "mmr": "maximal marginal relevance",
    "bm25": "best matching 25 lexical ranking",
    "qa": "question answering",
    "sota": "state of the art",
}


def _heuristic_rewrite(query: str) -> str:
    """Expand common academic acronyms and strip conversational filler."""
    cleaned = re.sub(
        r"^(?:can you|please|could you|tell me|explain|what is|what are)\s+",
        "",
        query.strip(),
        flags=re.IGNORECASE,
    ).strip(" ?.")
    tokens = cleaned.split()
    expanded: list[str] = []
    for tok in tokens:
        key = re.sub(r"[^a-z0-9]", "", tok.lower())
        expanded.append(tok)
        if key in _ACRONYM_EXPANSIONS:
            expanded.append(_ACRONYM_EXPANSIONS[key])
    return " ".join(expanded) or query.strip()


async def rewrite_query(
    query: str,
    llm_service: LLMProvider | None = None,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """Rewrite a conversational or terse query into a focused academic search query."""
    if llm_service is None:
        return _heuristic_rewrite(query)

    history_snippet = ""
    if conversation_history:
        recent = [
            f"{m['role']}: {m['content'][:200]}"
            for m in conversation_history[-4:]
            if m.get("content")
        ]
        if recent:
            history_snippet = "Conversation context:\n" + "\n".join(recent) + "\n\n"

    prompt = (
        "Rewrite the user's question into a concise, standalone academic literature search query. "
        "Resolve any pronouns using the conversation context if present. "
        "Return ONLY the rewritten search query text, nothing else.\n\n"
        f"{history_snippet}"
        f"User question: {query.strip()}"
    )
    try:
        resp = await llm_service.generate(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=120,
        )
        rewritten = resp.content.strip().strip('"').strip("'")
        return rewritten if len(rewritten) >= 3 else _heuristic_rewrite(query)
    except Exception as exc:
        logger.debug("LLM query rewrite failed, using heuristic fallback: %s", exc)
        return _heuristic_rewrite(query)


async def generate_multi_queries(
    query: str,
    num_queries: int = 3,
    llm_service: LLMProvider | None = None,
) -> list[str]:
    """Generate diverse query perspectives for multi-query retrieval."""
    base = query.strip()
    if num_queries <= 1:
        return [base]

    if llm_service is not None:
        prompt = (
            f"Generate {num_queries - 1} alternative academic search queries for the question below, "
            "each emphasizing different technical phrasing or synonyms. "
            "Return one query per line without numbering or bullets.\n\n"
            f"Question: {base}"
        )
        try:
            resp = await llm_service.generate(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )
            lines = [
                re.sub(r"^[\-\*\d.)\s]+", "", line).strip()
                for line in resp.content.splitlines()
                if line.strip()
            ]
            unique = [base]
            for line in lines:
                if line and line.lower() not in {u.lower() for u in unique}:
                    unique.append(line)
                if len(unique) >= num_queries:
                    break
            if len(unique) > 1:
                return unique
        except Exception as exc:
            logger.debug("LLM multi-query generation failed, using heuristic: %s", exc)

    # Deterministic academic reformulations fallback
    candidates = [
        base,
        _heuristic_rewrite(base),
        f"{base} methodology experimental results",
        f"{base} limitations evaluation benchmark",
    ]
    unique_fallback: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        norm = item.lower().strip()
        if norm and norm not in seen:
            seen.add(norm)
            unique_fallback.append(item.strip())
        if len(unique_fallback) >= num_queries:
            break
    return unique_fallback
