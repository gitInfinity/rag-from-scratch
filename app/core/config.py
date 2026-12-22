"""App settings, read from environment variables with defaults."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "rag-from-scratch"
    retrieve_k: int = 20
    top_n: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    log_level: str = "INFO"
    log_json: bool = False

    def __post_init__(self) -> None:
        if self.top_n > self.retrieve_k:
            raise ValueError(f"top_n ({self.top_n}) cannot be larger than retrieve_k ({self.retrieve_k})")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})"
            )

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.getenv
        return cls(
            app_name=env("RAG_APP_NAME", cls.app_name),
            retrieve_k=int(env("RAG_RETRIEVE_K", cls.retrieve_k)),
            top_n=int(env("RAG_TOP_N", cls.top_n)),
            chunk_size=int(env("RAG_CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(env("RAG_CHUNK_OVERLAP", cls.chunk_overlap)),
            database_url=env("RAG_DATABASE_URL", cls.database_url),
            log_level=env("RAG_LOG_LEVEL", cls.log_level),
            log_json=env("RAG_LOG_JSON", "false").lower() in ("1", "true", "yes"),
        )
