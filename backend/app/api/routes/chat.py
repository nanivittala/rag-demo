from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel
import json
import asyncio

from app.db.database import get_db
from app.core.retrieval import hybrid_search
from app.core.reranking import rerank
from app.core.routing import route_and_stream

router = APIRouter()


class ChatRequest(BaseModel):
    query: str
    preferred_provider: str | None = None  # "claude" | "openai" | "ollama" | None (auto)
    top_k: int = 5


@router.post("/chat")
async def chat(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """
    Full RAG pipeline:
    1. Hybrid search (vector + keyword + RRF)
    2. Cross-encoder reranking
    3. LLM routing with fallback
    4. SSE streaming response
    """
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    # Retrieve
    candidates = await hybrid_search(request.query, db, top_k=20)
    if not candidates:
        async def empty_stream():
            yield f"data: {json.dumps({'type': 'error', 'content': 'No relevant documents found.'})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    # Rerank
    reranked = rerank(request.query, candidates)

    # Build context
    context_chunks = reranked[:request.top_k]
    context = "\n\n---\n\n".join(
        f"[Source {i+1}: {c.metadata.get('filename', 'unknown')}]\n{c.content}"
        for i, c in enumerate(context_chunks)
    )

    # Retrieval confidence = average of top reranked scores (normalized 0-1)
    avg_score = sum(c.score for c in context_chunks) / len(context_chunks)
    retrieval_confidence = min(max(avg_score, 0), 1)

    # Route to LLM and stream
    stream, provider_used, routing_meta = await route_and_stream(
        query=request.query,
        context=context,
        retrieval_confidence=retrieval_confidence,
        preferred_provider=request.preferred_provider
    )

    sources = [
        {
            "id": c.id,
            "document_id": c.document_id,
            "filename": c.metadata.get("filename", "unknown"),
            "content_preview": c.content[:200] + "..." if len(c.content) > 200 else c.content,
            "score": round(c.score, 4),
            "vector_rank": c.vector_rank,
            "keyword_rank": c.keyword_rank
        }
        for c in context_chunks
    ]

    async def event_stream():
        # Send routing metadata first
        yield f"data: {json.dumps({'type': 'meta', 'routing': routing_meta, 'sources': sources})}\n\n"

        # Stream LLM response
        try:
            async for token in stream:
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
