"""OpenAI and Gemini REST adapters + factory function for provider-agnostic LLM usage."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.mock import MockLLMClient
from valuation_lab.schemas.experiment import LLMConfig

T = TypeVar("T", bound=BaseModel)


class OpenAILLMClient(BaseLLMClient):
    """Minimal OpenAI Chat Completions adapter using httpx (no heavy SDK lock-in)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI provider.")

    def _chat(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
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
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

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
        raw = self._chat(full_sys, user_prompt, json_mode=True)
        return response_model.model_validate_json(raw)

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return self._chat(system_prompt, user_prompt, json_mode=False)


class GeminiLLMClient(BaseLLMClient):
    """Minimal Google Gemini Generative Language API adapter using httpx."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.0,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required for Gemini provider.")

    def _generate(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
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
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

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
        raw = self._generate(full_sys, user_prompt, json_mode=True)
        return response_model.model_validate_json(raw)

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return self._generate(system_prompt, user_prompt, json_mode=False)


def create_llm_client(config: LLMConfig, seed: int = 42) -> BaseLLMClient:
    """Instantiate an LLMClient from ExperimentConfig.llm."""
    if config.provider == "mock":
        return MockLLMClient(seed=seed, model_name=config.model)
    if config.provider == "openai":
        return OpenAILLMClient(model=config.model, temperature=config.temperature)
    if config.provider == "gemini":
        return GeminiLLMClient(model=config.model, temperature=config.temperature)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")
