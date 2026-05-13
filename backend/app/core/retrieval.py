from typing import List, Tuple
from dataclasses import dataclass
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import numpy as np

from app.core.embeddings import embed_query
from app.config import get_settings

settings = get_settings()


@dataclass
class RetrievedChunk:
    id: str
    document_id: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    metadata: dict


def _reciprocal_rank_fusion(
    vector_results: List[Tuple[str, float]],
    keyword_results: List[Tuple[str, float]],
    k: int = 60
) -> List[Tuple[str, float]]:
    """
    Merge vector and keyword rankings using RRF.
    k=60 is the standard constant that balances rank influence.
    Returns (chunk_id, rrf_score) sorted descending.
    """
    scores: dict[str, float] = {}
    vector_ranks: dict[str, int] = {}
    keyword_ranks: dict[str, int] = {}

    for rank, (chunk_id, _) in enumerate(vector_results, 1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
        vector_ranks[chunk_id] = rank

    for rank, (chunk_id, _) in enumerate(keyword_results, 1):
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
        keyword_ranks[chunk_id] = rank

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked, vector_ranks, keyword_ranks


async def hybrid_search(
    query: str,
    session: AsyncSession,
    top_k: int = None
) -> List[RetrievedChunk]:
    """
    Hybrid search: vector similarity + full-text keyword search merged with RRF.
    """
    top_k = top_k or settings.retrieval_top_k
    query_embedding = embed_query(query)
    embedding_str = f"[{','.join(str(x) for x in query_embedding)}]"

    # Vector search via pgvector cosine similarity
    vector_sql = text("""
        SELECT id::text, content, metadata,
               1 - (embedding <=> :embedding::vector) AS score
        FROM chunks
        ORDER BY embedding <=> :embedding::vector
        LIMIT :limit
    """)

    vector_rows = await session.execute(
        vector_sql,
        {"embedding": embedding_str, "limit": top_k}
    )
    vector_results = [(row.id, row.score) for row in vector_rows]
    vector_data = {row[0]: row for row in vector_rows}

    # Full-text keyword search via pg_trgm + tsvector
    keyword_sql = text("""
        SELECT id::text, content, metadata,
               ts_rank(to_tsvector('english', content), plainto_tsquery('english', :query)) AS score
        FROM chunks
        WHERE to_tsvector('english', content) @@ plainto_tsquery('english', :query)
        ORDER BY score DESC
        LIMIT :limit
    """)

    keyword_rows = await session.execute(
        keyword_sql,
        {"query": query, "limit": top_k}
    )
    keyword_results = [(row.id, row.score) for row in keyword_rows]

    # Re-fetch all candidate chunks
    all_ids = list({r[0] for r in vector_results} | {r[0] for r in keyword_results})
    if not all_ids:
        return []

    chunks_sql = text("""
        SELECT id::text, document_id::text, content, metadata
        FROM chunks
        WHERE id::text = ANY(:ids)
    """)
    chunks_rows = await session.execute(chunks_sql, {"ids": all_ids})
    chunks_map = {row.id: row for row in chunks_rows}

    # Merge with RRF
    ranked, vector_ranks, keyword_ranks = _reciprocal_rank_fusion(
        vector_results, keyword_results
    )

    results = []
    for chunk_id, rrf_score in ranked[:top_k]:
        if chunk_id not in chunks_map:
            continue
        row = chunks_map[chunk_id]
        results.append(RetrievedChunk(
            id=chunk_id,
            document_id=row.document_id,
            content=row.content,
            score=rrf_score,
            vector_rank=vector_ranks.get(chunk_id),
            keyword_rank=keyword_ranks.get(chunk_id),
            metadata=row.metadata or {}
        ))

    return results
