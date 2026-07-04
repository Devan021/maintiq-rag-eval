from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MaintIQ RAG Eval Lab"
    database_url: str = "postgresql://maintiq:maintiq@localhost:55432/maintiq"

    embedding_provider: Literal["hash", "openai"] = "hash"
    embedding_dimensions: int = 384
    openai_embedding_model: str = "text-embedding-3-small"

    chat_provider: Literal["extractive", "openai"] = "extractive"
    openai_chat_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None

    chunk_size: int = 900
    chunk_overlap: int = 150
    dense_top_k: int = 8
    sparse_top_k: int = 8
    final_top_k: int = 5
    rrf_k: int = 60
    min_rrf_score: float = 0.015

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    sample_corpus_dir: str = Field(default="data/sample_corpus")
    eval_dataset_path: str = Field(default="data/eval/golden.jsonl")


@lru_cache
def get_settings() -> Settings:
    return Settings()
