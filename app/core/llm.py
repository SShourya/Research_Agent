"""
Return a ChatModel instance based on AGENT_LLM_PROVIDER.

Centralising construction here means the rest of the code never imports
provider-specific classes directly, making provider swaps a one-line config
change.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from app.core.config import settings


@lru_cache()
def get_llm() -> BaseChatModel:
    if settings.AGENT_LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(  # type: ignore[call-arg]
            model=settings.AGENT_MODEL_NAME,
            api_key=settings.AGENT_ANTHROPIC_API_KEY,
            temperature=0,
        )

    # Default: OpenAI
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.AGENT_MODEL_NAME,
        api_key=settings.AGENT_OPENAI_API_KEY,  # type: ignore[arg-type]
        temperature=0,
    )


@lru_cache()
def get_embeddings():
    """Return an Embeddings instance.  Currently always OpenAI."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.AGENT_EMBEDDING_MODEL,
        api_key=settings.AGENT_OPENAI_API_KEY,  # type: ignore[arg-type]
    )
