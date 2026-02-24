from __future__ import annotations

import requests
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

from .config import (
    HF_API_BASE_URL,
    HF_API_KEY,
    HF_MAX_NEW_TOKENS,
    HF_MODEL_ID,
    HF_RETRY_BACKOFF_SECONDS,
    HF_RETRY_TOTAL,
    HF_TEMPERATURE,
    HF_TIMEOUT_SECONDS,
    LLM_PROVIDER,
)


class LLMProviderError(Exception):
    def __init__(self, message: str, status_code: int = 502, error_code: str = "llm_provider_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


@dataclass
class ProviderResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    provider: str
    model: str
    raw: Optional[Dict[str, Any]] = None


class HuggingFaceProvider:
    def __init__(self) -> None:
        self.model_id = HF_MODEL_ID
        self.url = HF_API_BASE_URL.rstrip("/")
        self.timeout = HF_TIMEOUT_SECONDS
        self.session = requests.Session()

        retry = Retry(
            total=HF_RETRY_TOTAL,
            connect=HF_RETRY_TOTAL,
            read=HF_RETRY_TOTAL,
            status=HF_RETRY_TOTAL,
            backoff_factor=HF_RETRY_BACKOFF_SECONDS,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("POST",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def generate(self, prompt: str) -> ProviderResponse:
        headers = {
            "Authorization": f"Bearer {HF_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "max_tokens": HF_MAX_NEW_TOKENS,
            "temperature": HF_TEMPERATURE,
        }

        try:
            response = self.session.post(self.url, headers=headers, json=payload, timeout=self.timeout)
        except requests.Timeout as exc:
            raise LLMProviderError("Hugging Face request timed out", status_code=504, error_code="llm_timeout") from exc
        except requests.RequestException as exc:
            raise LLMProviderError("Hugging Face request failed", status_code=502, error_code="llm_request_failed") from exc

        if response.status_code >= 400:
            error_msg = response.text[:300] if response.text else "unknown_error"
            raise LLMProviderError(
                f"Hugging Face API error ({response.status_code}): {error_msg}",
                status_code=502,
                error_code="llm_upstream_error",
            )

        data = response.json()
        generated_text = ""
        if isinstance(data, dict):
            choices = data.get("choices") or []
            if choices:
                message = choices[0].get("message") or {}
                generated_text = message.get("content", "")

        if not generated_text:
            raise LLMProviderError("Empty generation from Hugging Face", status_code=502, error_code="llm_empty_output")

        usage = data.get("usage") if isinstance(data, dict) else None
        prompt_tokens = int((usage or {}).get("prompt_tokens", max(1, len(prompt.split()))))
        completion_tokens = int((usage or {}).get("completion_tokens", max(1, len(generated_text.split()))))
        total_tokens = int((usage or {}).get("total_tokens", prompt_tokens + completion_tokens))

        return ProviderResponse(
            text=generated_text.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            provider="huggingface",
            model=self.model_id,
            raw=data if isinstance(data, dict) else {"result": data},
        )


class OpenAIProviderPlaceholder:
    def generate(self, prompt: str) -> ProviderResponse:  # pragma: no cover
        raise LLMProviderError(
            "OpenAI provider placeholder is not implemented in this build",
            status_code=501,
            error_code="provider_not_implemented",
        )


@lru_cache(maxsize=1)
def get_provider():
    if LLM_PROVIDER == "huggingface":
        return HuggingFaceProvider()
    if LLM_PROVIDER == "openai":
        return OpenAIProviderPlaceholder()
    raise LLMProviderError("Unsupported LLM provider", status_code=500, error_code="invalid_provider")
