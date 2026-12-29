"""Provider-agnostic LLM adapter interface (local-first default, zero committed secrets).

Designed in Phase 5 as an isolated contract. Not connected to the full SECUENCE
investigation pipeline until Phase 9.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import httpx


@dataclass(frozen=True)
class LLMRequest:
    """Typed LLM request keeping system instructions strictly separate from untrusted data."""

    system_prompt: str
    user_prompt: str
    temperature: float = 0.0
    max_tokens: int = 512
    response_format_json: bool = True


@dataclass(frozen=True)
class LLMResponse:
    """Typed LLM response with provider provenance and token estimates."""

    text: str
    provider: str
    model: str
    prompt_tokens_est: int
    completion_tokens_est: int
    is_mock: bool = False
    raw_metadata: dict[str, object] = field(default_factory=dict)


class BaseLLMAdapter(ABC):
    """Minimal swappable contract for local, API, and mock LLM providers."""

    provider_name: str

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a single bounded text/JSON generation request."""


class DeterministicMockAdapter(BaseLLMAdapter):
    """Offline, zero-cost mock adapter for unit tests and contract verification."""

    provider_name = "mock"

    def __init__(self, canned_response: str, model: str = "deterministic-mock-v1") -> None:
        self.canned_response = canned_response
        self.model = model

    def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_est = max(1, (len(request.system_prompt) + len(request.user_prompt)) // 4)
        comp_est = max(1, len(self.canned_response) // 4)
        return LLMResponse(
            text=self.canned_response,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens_est=prompt_est,
            completion_tokens_est=comp_est,
            is_mock=True,
            raw_metadata={"temperature": request.temperature, "json_mode": request.response_format_json},
        )


class OllamaAdapter(BaseLLMAdapter):
    """Local-first Ollama HTTP adapter using httpx (zero API cost, data stays on device)."""

    provider_name = "ollama_local"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL", "llama3.2:3b")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, request: LLMRequest) -> LLMResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "stream": False,
            "system": request.system_prompt,
            "prompt": request.user_prompt,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.response_format_json:
            payload["format"] = "json"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = str(data.get("response", ""))
        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=self.model,
            prompt_tokens_est=int(data.get("prompt_eval_count", max(1, len(request.user_prompt) // 4))),
            completion_tokens_est=int(data.get("eval_count", max(1, len(text) // 4))),
            is_mock=False,
            raw_metadata={"done_reason": data.get("done_reason")},
        )


class OpenAICompatibleAdapter(BaseLLMAdapter):
    """Adapter for OpenAI-compatible endpoints (API key loaded strictly from env)."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "LLM_API_KEY",
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL", "")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

    def generate(self, request: LLMRequest) -> LLMResponse:
        api_key = os.getenv(self.api_key_env, "")
        if not self.base_url or not self.model:
            raise ValueError("OpenAICompatibleAdapter requires base_url and model configuration.")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if request.response_format_json:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            text=str(choice),
            provider=self.provider_name,
            model=self.model,
            prompt_tokens_est=int(usage.get("prompt_tokens", max(1, len(request.user_prompt) // 4))),
            completion_tokens_est=int(usage.get("completion_tokens", max(1, len(str(choice)) // 4))),
            is_mock=False,
            raw_metadata={"finish_reason": data["choices"][0].get("finish_reason")},
        )


def build_llm_adapter_from_env() -> BaseLLMAdapter:
    """Resolve adapter from environment without committing credentials."""
    provider = os.getenv("LLM_PROVIDER", "local").strip().lower()
    if provider in ("local", "ollama"):
        return OllamaAdapter()
    if provider == "openai_compatible":
        return OpenAICompatibleAdapter()
    if provider == "mock":
        return DeterministicMockAdapter('{"status": "mock", "message": "isolated test"}')
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
