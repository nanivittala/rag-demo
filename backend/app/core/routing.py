from typing import AsyncIterator, List
from enum import Enum
import asyncio
import time
import logging

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    CLAUDE = "claude"
    OPENAI = "openai"


def compute_complexity_score(query: str, retrieval_confidence: float) -> float:
    """
    Lightweight complexity classifier.
    Combines query complexity signals with retrieval confidence.
    Score 0-1: low = route to local, high = route to Claude.
    """
    score = 0.0

    # Query length signal
    word_count = len(query.split())
    if word_count > 50:
        score += 0.3
    elif word_count > 20:
        score += 0.15

    # Multi-part question signal
    question_words = sum(1 for w in ["and", "also", "additionally", "compare", "contrast", "explain", "analyze"] if w in query.lower())
    score += min(question_words * 0.1, 0.3)

    # Low retrieval confidence → harder question → needs better model
    if retrieval_confidence < 0.5:
        score += 0.3
    elif retrieval_confidence < 0.7:
        score += 0.15

    return min(score, 1.0)


def select_provider(complexity_score: float) -> LLMProvider:
    """Route based on complexity thresholds."""
    if complexity_score < settings.complexity_threshold_local:
        return LLMProvider.OLLAMA
    elif complexity_score < settings.complexity_threshold_claude:
        return LLMProvider.CLAUDE
    else:
        return LLMProvider.CLAUDE  # Claude for highest complexity


async def stream_ollama(prompt: str, context: str) -> AsyncIterator[str]:
    import httpx
    full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", f"{settings.ollama_base_url}/api/generate", json={
            "model": "llama3.1:8b",
            "prompt": full_prompt,
            "stream": True
        }) as response:
            import json
            async for line in response.aiter_lines():
                if line:
                    data = json.loads(line)
                    if "response" in data:
                        yield data["response"]
                    if data.get("done"):
                        break


async def stream_claude(prompt: str, context: str, system: str) -> AsyncIterator[str]:
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    async with client.messages.stream(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=system,
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {prompt}"
        }]
    ) as stream:
        async for text in stream.text_stream:
            yield text


async def stream_openai(prompt: str, context: str, system: str) -> AsyncIterator[str]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    stream = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {prompt}"}
        ],
        stream=True,
        max_tokens=1024
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


async def route_and_stream(
    query: str,
    context: str,
    retrieval_confidence: float,
    preferred_provider: str | None = None
) -> tuple[AsyncIterator[str], str, dict]:
    """
    Main routing entrypoint.
    Returns (stream, provider_used, routing_metadata).
    Falls back: Claude → OpenAI → Ollama.
    """
    system = (
        "You are a helpful assistant. Answer the user's question based on the provided context. "
        "If the context doesn't contain enough information, say so clearly. "
        "Cite specific parts of the context when relevant."
    )

    complexity = compute_complexity_score(query, retrieval_confidence)
    provider = LLMProvider(preferred_provider) if preferred_provider else select_provider(complexity)

    routing_meta = {
        "complexity_score": complexity,
        "selected_provider": provider.value,
        "retrieval_confidence": retrieval_confidence,
        "fallback_used": False,
        "latency_ms": None
    }

    start = time.time()

    # Try primary provider, fall back sequentially
    fallback_order = {
        LLMProvider.CLAUDE: [LLMProvider.CLAUDE, LLMProvider.OPENAI, LLMProvider.OLLAMA],
        LLMProvider.OPENAI: [LLMProvider.OPENAI, LLMProvider.CLAUDE, LLMProvider.OLLAMA],
        LLMProvider.OLLAMA: [LLMProvider.OLLAMA, LLMProvider.CLAUDE, LLMProvider.OPENAI],
    }

    for attempt_provider in fallback_order[provider]:
        try:
            if attempt_provider == LLMProvider.CLAUDE:
                stream = stream_claude(query, context, system)
            elif attempt_provider == LLMProvider.OPENAI:
                stream = stream_openai(query, context, system)
            else:
                stream = stream_ollama(query, context)

            if attempt_provider != provider:
                routing_meta["fallback_used"] = True
                routing_meta["selected_provider"] = attempt_provider.value
                logger.warning(f"Fell back from {provider} to {attempt_provider}")

            routing_meta["latency_ms"] = int((time.time() - start) * 1000)
            return stream, attempt_provider.value, routing_meta

        except Exception as e:
            logger.error(f"Provider {attempt_provider} failed: {e}")
            continue

    raise RuntimeError("All LLM providers failed")
