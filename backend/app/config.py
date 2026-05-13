from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    postgres_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/ragdb"
    redis_url: str = "redis://localhost:6379"

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"

    complexity_threshold_local: float = 0.3
    complexity_threshold_claude: float = 0.7

    # Retrieval
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    chunk_size: int = 512
    chunk_overlap: float = 0.1

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
