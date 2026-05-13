from typing import List
from sentence_transformers import CrossEncoder
from functools import lru_cache

from app.core.retrieval import RetrievedChunk
from app.config import get_settings

settings = get_settings()

RERANKER_MODEL = "BAAI/bge-reranker-base"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


def rerank(query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """
    Cross-encoder reranking on top-k candidates from hybrid search.
    Much more accurate than bi-encoder similarity alone — evaluates
    query+chunk together rather than independently.
    """
    if not chunks:
        return []

    reranker = get_reranker()
    pairs = [(query, chunk.content) for chunk in chunks]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []
    for chunk, score in ranked[:settings.rerank_top_k]:
        chunk.score = float(score)
        results.append(chunk)

    return results
