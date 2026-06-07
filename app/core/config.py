from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    AGENT_LLM_PROVIDER: Literal["openai", "anthropic"] = "openai"
    AGENT_OPENAI_API_KEY: str = ""
    AGENT_ANTHROPIC_API_KEY: str = ""
    AGENT_MODEL_NAME: str = "gpt-4o-mini"

    # Embeddings
    AGENT_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Vector store
    AGENT_VECTOR_STORE_TOP_K: int = 4
    AGENT_CHUNK_SIZE: int = 500
    AGENT_CHUNK_OVERLAP: int = 50

    # Agent limits
    AGENT_MAX_ITERATIONS: int = 10
    AGENT_TOOL_FAILURE_BUDGET: int = 3

    # Logging
    AGENT_LOG_LEVEL: str = "INFO"
    AGENT_LOG_FORMAT: Literal["json", "text"] = "json"

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
