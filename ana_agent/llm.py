# ana_agent/llm.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from langchain_openai import ChatOpenAI  # langchain-openai integration


@dataclass(frozen=True)
class LLMBundle:
    """
    Simple wrapper in case you later add multiple models (e.g., cheap vs premium).
    For now it's just one ChatOpenAI instance.
    """
    chat: ChatOpenAI


def build_llm(settings) -> LLMBundle:
    """
    Build the OpenAI chat model used by the Ana agent.

    Requirements:
      - langchain-openai installed
      - OPENAI_API_KEY set in env or .env (loaded by config.py)
    """
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Put it in your environment or .env file. "
            "Example: OPENAI_API_KEY=sk-..."
        )

    # ChatOpenAI reads OPENAI_API_KEY from environment by default, but we pass it
    # explicitly to eliminate ambiguity across shells/launchers.
    chat = ChatOpenAI(
        model=settings.openai_model,
        temperature=settings.temperature,
        openai_api_key=settings.openai_api_key,
    )

    return LLMBundle(chat=chat)
