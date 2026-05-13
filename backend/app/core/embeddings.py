from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from functools import lru_cache

from app.config import get_settings

settings = get_settings()


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load once, reuse across requests."""
    return SentenceTransformer(
        settings.embedding_model,
        trust_remote_code=True  # required for nomic-embed-text
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts using nomic-embed-text.
    Returns list of 768-dim vectors.
    """
    model = get_embedding_model()
    # nomic-embed-text uses task prefix for better retrieval performance
    prefixed = [f"search_document: {t}" for t in texts]
    embeddings = model.encode(prefixed, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a search query with query-specific prefix."""
    model = get_embedding_model()
    embedding = model.encode(
        f"search_query: {query}",
        normalize_embeddings=True
    )
    return embedding.tolist()
