"""OpenAI, DeepSeek, and Gemini REST adapters + factory with optional disk cache & ledger."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.cache import CachedLLMClient, extract_json_payload
from valuation_lab.llm.cost import CostLedger, LLMResponseEnvelope
from valuation_lab.llm.mock import MockLLMClient
from valuation_lab.schemas.experiment import LLMConfig

T = TypeVar("T", bound=BaseModel)


class OpenAILLMClient(BaseLLMClient):
    """Minimal OpenAI Chat Completions adapter using httpx (no heavy SDK lock-in)."""

    provider_name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self._http_client = http_client
        self.last_reasoning_content: str | None = None
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI provider.")

    def _build_payload(
        self, system_prompt: str, user_prompt: str, json_mode: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def complete_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponseEnvelope:
        payload = self._build_payload(system_prompt, user_prompt, json_mode)
        headers = {"Authorization": f"Bearer {self.api_key}"}

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=120.0)
        try:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                client.close()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        self.last_reasoning_content = reasoning

        return LLMResponseEnvelope(
            provider=self.provider_name,
            model=self.model,
            content=content,
            reasoning_content=reasoning,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            reasoning_tokens=int(comp_details.get("reasoning_tokens", 0)),
        )

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        schema_hint = json.dumps(response_model.model_json_schema())
        full_sys = (
            f"{system_prompt}\nRespond ONLY with valid JSON matching this schema:\n{schema_hint}"
        )
        env = self.complete_raw(
            system_prompt=full_sys, user_prompt=user_prompt, json_mode=True, metadata=metadata
        )
        return response_model.model_validate_json(extract_json_payload(env.content))

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        env = self.complete_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=False,
            metadata=metadata,
        )
        return env.content


class DeepSeekLLMClient(OpenAILLMClient):
    """DeepSeek OpenAI-compatible adapter supporting deepseek-chat & deepseek-reasoner.

    - Reads API key strictly from os.environ["DEEPSEEK_API_KEY"] (unless passed explicitly).
    - Automatically omits unsupported 'temperature' and 'response_format' for deepseek-reasoner,
      preserving 'reasoning_content' and applying tolerant JSON / Markdown fence extraction.
    """

    provider_name = "deepseek"

    def __init__(
        self,
        model: str = "deepseek-chat",
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        http_client: httpx.Client | None = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        )
        if not resolved_key:
            raise ValueError(
                "DEEPSEEK_API_KEY environment variable is required for DeepSeek provider."
            )
        super().__init__(
            model=model,
            temperature=temperature,
            api_key=resolved_key,
            base_url=base_url,
            http_client=http_client,
        )

    @property
    def is_reasoner(self) -> bool:
        return "reasoner" in self.model.lower()

    def _build_payload(
        self, system_prompt: str, user_prompt: str, json_mode: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not self.is_reasoner:
            payload["temperature"] = self.temperature
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
        return payload


class GeminiLLMClient(BaseLLMClient):
    """Minimal Google Gemini Generative Language API adapter using httpx."""

    provider_name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.0,
        api_key: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self._http_client = http_client
        self.last_reasoning_content: str | None = None
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required for Gemini provider.")

    def complete_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponseEnvelope:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        gen_cfg: dict[str, Any] = {"temperature": self.temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=120.0)
        try:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                client.close()

        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata") or {}
        return LLMResponseEnvelope(
            provider=self.provider_name,
            model=self.model,
            content=text,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
        )

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        schema_hint = json.dumps(response_model.model_json_schema())
        full_sys = (
            f"{system_prompt}\nRespond ONLY with valid JSON matching this schema:\n{schema_hint}"
        )
        env = self.complete_raw(
            system_prompt=full_sys, user_prompt=user_prompt, json_mode=True, metadata=metadata
        )
        return response_model.model_validate_json(extract_json_payload(env.content))

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        env = self.complete_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=False,
            metadata=metadata,
        )
        return env.content


def create_llm_client(
    config: LLMConfig,
    *,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    ledger: CostLedger | None = None,
    role: str = "eval",
    use_cache: bool = True,
) -> BaseLLMClient:
    """Instantiate an LLMClient from LLMConfig, optionally wrapped with disk cache & CostLedger."""
    client: BaseLLMClient
    if config.provider == "mock":
        client = MockLLMClient(seed=seed, model_name=config.model)
    elif config.provider == "openai":
        client = OpenAILLMClient(model=config.model, temperature=config.temperature)
    elif config.provider == "deepseek":
        client = DeepSeekLLMClient(model=config.model, temperature=config.temperature)
    elif config.provider == "gemini":
        client = GeminiLLMClient(model=config.model, temperature=config.temperature)
    else:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")

    if use_cache and cache_dir is not None and config.provider != "mock":
        effective_temp = (
            None
            if (config.provider == "deepseek" and "reasoner" in config.model.lower())
            else config.temperature
        )
        return CachedLLMClient(
            client,
            provider=config.provider,
            model=config.model,
            temperature=effective_temp,
            seed=seed,
            cache_dir=cache_dir,
            ledger=ledger,
            role=role,
        )
    return client
