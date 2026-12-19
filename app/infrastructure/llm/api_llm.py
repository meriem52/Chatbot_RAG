# app/infrastructure/llm/api_llm.py
"""
Cloud LLM adapter for any OpenAI-compatible chat API.

One adapter covers several providers, because they all expose the same
`/chat/completions` endpoint:

    provider     default base URL                                        key env var
    ----------   -----------------------------------------------------   ------------------
    gemini       https://generativelanguage.googleapis.com/v1beta/openai/ GEMINI_API_KEY
    groq         https://api.groq.com/openai/v1                          GROQ_API_KEY
    openai       https://api.openai.com/v1                               OPENAI_API_KEY
    openrouter   https://openrouter.ai/api/v1                            OPENROUTER_API_KEY
    mistral      https://api.mistral.ai/v1                               MISTRAL_API_KEY

The key can also be given with PAPERLENS_LLM_API_KEY (takes priority) and
the URL can be overridden with PAPERLENS_LLM_API_BASE_URL.

Free tiers are rate-limited (HTTP 429): the adapter retries with an
exponential back-off, so a full evaluation run does not stop halfway.

After every call the adapter stores statistics in `last_stats`, with the
same keys as the Ollama adapter, so the logger and the UI work unchanged.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from app.config.settings import Settings
from app.domain.exceptions import LLMError
from app.domain.repositories.llm import LLMPort

logger = logging.getLogger("paperlens.infrastructure.llm")

PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "llama-3.3-70b-versatile",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": "meta-llama/llama-3.3-70b-instruct",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "model": "mistral-small-latest",
    },
}

_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)\s*", re.DOTALL)

def resolve_model(settings: Settings) -> str:
    """Model id for the API: explicit setting, else the provider default."""
    preset = PROVIDERS.get(settings.llm_provider, {})
    explicit = (settings.llm_api_model or "").strip()
    if explicit:
        return explicit
    return preset.get("model", settings.llm_model)


class ApiLLM(LLMPort):
    def __init__(self, settings: Settings) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "The 'openai' package is missing: pip install openai"
            ) from exc

        self.settings = settings
        self.provider = settings.llm_provider
        preset = PROVIDERS.get(self.provider, {})

        base_url = settings.llm_api_base_url or preset.get("base_url")
        if not base_url:
            raise LLMError(
                f"Unknown provider '{self.provider}' and no "
                "PAPERLENS_LLM_API_BASE_URL given."
            )

        key_env = preset.get("key_env", "")
        api_key = settings.llm_api_key or _env_value(key_env)
        if not api_key:
            hint = f"{key_env} or " if key_env else ""
            raise LLMError(
                f"Missing API key for provider '{self.provider}': set "
                f"{hint}PAPERLENS_LLM_API_KEY in .env"
            )

        self.model = resolve_model(settings)
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=settings.llm_api_timeout,
            max_retries=0,  # retries are handled below, with a visible log
        )
        self.last_stats: dict[str, Any] | None = None
        self._reasoning_supported = True
        logger.info("LLM API: provider=%s model=%s url=%s",
                    self.provider, self.model, base_url)

    # ------------------------------------------------------------------

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.settings.temperature,
        }
        if self.settings.llm_max_tokens:
            kwargs["max_tokens"] = self.settings.llm_max_tokens
        if self.settings.seed is not None and self.provider in ("openai", "groq"):
            kwargs["seed"] = self.settings.seed
        if (self.provider == "gemini" and not self.settings.llm_think
                and self._reasoning_supported):
            # Gemini 2.5 "thinks" by default: switch it off for RAG answers.
            kwargs["reasoning_effort"] = "none"

        attempts = self.settings.llm_api_max_retries + 1
        delay = self.settings.llm_api_retry_delay
        t0 = time.perf_counter()
        response = None

        for attempt in range(1, attempts + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                retryable, reason = True, type(exc).__name__
            except APIStatusError as exc:
                retryable = exc.status_code >= 500
                reason = f"HTTP {exc.status_code}: {_short(exc)}"
                if exc.status_code == 400 and "reasoning_effort" in kwargs:
                    # Model without thinking control: retry without it.
                    kwargs.pop("reasoning_effort")
                    self._reasoning_supported = False
                    logger.info("reasoning_effort not supported, retrying without it")
                    continue
                if not retryable:
                    raise LLMError(f"{self.provider} API error ({reason})") from exc
            except Exception as exc:
                raise LLMError(f"{self.provider} API call failed: {exc}") from exc

            if attempt == attempts:
                raise LLMError(
                    f"{self.provider} API failed after {attempts} attempts ({reason})"
                )
            logger.warning("LLM API %s, retry %d/%d in %.0fs",
                           reason, attempt, attempts - 1, delay)
            time.sleep(delay)
            delay *= 2

        if response is None:
            raise LLMError(f"{self.provider} API returned no response")

        elapsed = time.perf_counter() - t0
        answer = _THINK_BLOCK.sub("", self._content(response)).strip()
        self.last_stats = self._collect_stats(response, elapsed)
        self._attach_impacts(self.last_stats)

        if not answer:
            finish = self._finish_reason(response)
            raise LLMError(
                f"{self.provider} returned an empty answer "
                f"(finish_reason={finish}; increase PAPERLENS_LLM_MAX_TOKENS?)"
            )
        return answer

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------

    def _collect_stats(self, response: Any, elapsed: float) -> dict[str, Any]:
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        gen_tokens = getattr(usage, "completion_tokens", 0) or 0
        return {
            "provider": self.provider,
            "model": self.model,
            "total_s": elapsed,
            "load_s": 0.0,
            "prompt_tokens": prompt_tokens,
            "prompt_s": 0.0,
            "gen_tokens": gen_tokens,
            "gen_s": elapsed,
            "tokens_per_s": gen_tokens / elapsed if elapsed else 0.0,
        }

    def _attach_impacts(self, stats: dict[str, Any]) -> None:
        """Add the EcoLogits estimate (energy, CO2, water) to the stats."""
        if not self.settings.green_enabled:
            return
        from app.infrastructure.green.impacts import api_impacts
        stats["impacts"] = api_impacts(
            provider=self.provider,
            model=self.model,
            output_tokens=stats["gen_tokens"],
            input_tokens=stats["prompt_tokens"],
            latency_s=stats["total_s"],
            zone=self.settings.green_api_zone,
            override=self.settings.green_ecologits_model,
        )

    @staticmethod
    def _content(response: Any) -> str:
        try:
            return response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected API response shape: {exc}") from exc

    @staticmethod
    def _finish_reason(response: Any) -> str:
        try:
            return str(response.choices[0].finish_reason)
        except Exception:
            return "unknown"


def _env_value(name: str) -> str | None:
    """Read a variable from the environment, then from the .env file."""
    if not name:
        return None
    if os.environ.get(name):
        return os.environ[name]
    try:
        from dotenv import dotenv_values
        return dotenv_values(".env").get(name) or None
    except Exception:
        return None


def _short(exc: Exception, limit: int = 300) -> str:
    text = str(exc).replace("\n", " ")
    return text[:limit]
