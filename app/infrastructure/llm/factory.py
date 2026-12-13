# app/infrastructure/llm/factory.py
"""
Choose the LLM adapter from Settings.llm_provider.

    PAPERLENS_LLM_PROVIDER=gemini      -> ApiLLM (Google Gemini, default)
    PAPERLENS_LLM_PROVIDER=groq        -> ApiLLM (Groq)
    PAPERLENS_LLM_PROVIDER=openai      -> ApiLLM (OpenAI)
    PAPERLENS_LLM_PROVIDER=openrouter  -> ApiLLM (OpenRouter)
    PAPERLENS_LLM_PROVIDER=mistral     -> ApiLLM (Mistral)
    PAPERLENS_LLM_PROVIDER=custom      -> ApiLLM (+ PAPERLENS_LLM_API_BASE_URL)
    PAPERLENS_LLM_PROVIDER=ollama      -> OllamaLLM (local, kept for the
                                          "API vs local" comparison)
"""

from __future__ import annotations

from app.config.settings import Settings
from app.domain.repositories.llm import LLMPort


def build_llm(settings: Settings) -> LLMPort:
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        from app.infrastructure.llm.ollama_llm import OllamaLLM
        return OllamaLLM(settings)

    from app.infrastructure.llm.api_llm import ApiLLM
    return ApiLLM(settings)


def describe_llm(settings: Settings) -> str:
    """Short 'provider / model' label for logs, UI and eval reports."""
    provider = settings.llm_provider.lower().strip()
    if provider == "ollama":
        return f"ollama / {settings.llm_model}"
    from app.infrastructure.llm.api_llm import resolve_model
    return f"{provider} / {resolve_model(settings)}"
