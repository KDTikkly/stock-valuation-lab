"""Disk-backed LLM response cache with inference-param keys and error-safe write semantics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.cost import CostLedger, LLMResponseEnvelope

T = TypeVar("T", bound=BaseModel)


def extract_json_payload(raw_text: str) -> str:
    """Tolerantly extract a JSON object string from raw text or Markdown code fences.

    Tries in order:
      1. Raw stripped text (if valid JSON object)
      2. First Markdown fenced block (```json ... ``` or ``` ... ```)
      3. Balanced outermost '{ ... }' substring
    """
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            json.loads(stripped)
            return stripped
        except json.JSONDecodeError:
            pass

    # Strip Markdown fenced code blocks if present
    if "```" in stripped:
        parts = stripped.split("```")
        for idx in range(1, len(parts), 2):
            block = parts[idx].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            try:
                json.loads(block)
                return block
            except json.JSONDecodeError:
                continue

    # Balanced outermost brace scan (handles leading/trailing explanatory prose)
    start = stripped.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(stripped)):
            ch = stripped[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = stripped[start : i + 1]
                        try:
                            json.loads(candidate)
                            return candidate
                        except json.JSONDecodeError:
                            break
    return stripped


def compute_cache_key(
    *,
    provider: str,
    model: str,
    temperature: float | None,
    system_prompt: str,
    user_prompt: str,
    sample_id: str,
    seed: int,
    response_kind: str,
) -> str:
    """Deterministic SHA-256 cache key incorporating inference params (temperature, seed, etc.)."""
    prompt_hash = hashlib.sha256(
        f"{system_prompt}\n---\n{user_prompt}".encode()
    ).hexdigest()
    key_obj = {
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "prompt_hash": prompt_hash,
        "sample_id": sample_id,
        "seed": seed,
        "response_kind": response_kind,
    }
    return hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()


class CachedLLMClient(BaseLLMClient):
    """Wraps any BaseLLMClient with disk caching & CostLedger accounting.

    Guarantees:
      - Cache key includes (provider, model, temperature, prompt_hash, sample_id, seed, kind).
      - ONLY successful model responses are written to disk; transient HTTP/network errors
        (e.g. 429, 500, 502, 503, timeouts) propagate immediately without polluting the cache.
    """

    def __init__(
        self,
        inner: BaseLLMClient,
        *,
        provider: str,
        model: str,
        temperature: float | None = 0.0,
        seed: int = 42,
        cache_dir: str | Path = ".cache/llm_responses",
        ledger: CostLedger | None = None,
        role: str = "eval",
    ) -> None:
        self.inner = inner
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self.role = role
        self.last_reasoning_content: str | None = None
        self.last_envelope: LLMResponseEnvelope | None = None

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> LLMResponseEnvelope | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        env = LLMResponseEnvelope.model_validate_json(path.read_text(encoding="utf-8"))
        env.cached_hit = True
        return env

    def _write_cache(self, key: str, envelope: LLMResponseEnvelope) -> None:
        to_store = envelope.model_copy(update={"cached_hit": False})
        self._cache_path(key).write_text(to_store.model_dump_json(indent=2), encoding="utf-8")

    def _invoke_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool,
        response_kind: str,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponseEnvelope:
        meta = metadata or {}
        sample_id = str(meta.get("snapshot_id", "default"))
        key = compute_cache_key(
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sample_id=sample_id,
            seed=self.seed,
            response_kind=response_kind,
        )

        cached = self._read_cache(key)
        if cached is not None:
            self.last_envelope = cached
            self.last_reasoning_content = cached.reasoning_content
            if self.ledger is not None:
                self.ledger.record_response(cached, role=self.role)
            return cached

        # Delegate to underlying provider. Any exception (429/5xx/network) bypasses cache write.
        if hasattr(self.inner, "complete_raw"):
            envelope: LLMResponseEnvelope = self.inner.complete_raw(  # type: ignore[attr-defined]
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_mode=json_mode,
                metadata=meta,
            )
        else:
            text = self.inner.complete_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                metadata=meta,
            )
            envelope = LLMResponseEnvelope(
                provider=self.provider,
                model=self.model,
                content=text,
                reasoning_content=getattr(self.inner, "last_reasoning_content", None),
            )

        self._write_cache(key, envelope)
        self.last_envelope = envelope
        self.last_reasoning_content = envelope.reasoning_content
        if self.ledger is not None:
            self.ledger.record_response(envelope, role=self.role)
        return envelope

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        if hasattr(self.inner, "complete_raw"):
            schema_hint = json.dumps(response_model.model_json_schema())
            full_sys = (
                f"{system_prompt}\n"
                f"Respond ONLY with valid JSON matching this schema:\n{schema_hint}"
            )
            env = self._invoke_raw(
                system_prompt=full_sys,
                user_prompt=user_prompt,
                json_mode=True,
                response_kind=response_model.__name__,
                metadata=metadata,
            )
            cleaned = extract_json_payload(env.content)
            return response_model.model_validate_json(cleaned)

        # Fallback for MockLLMClient or custom test doubles without complete_raw
        meta = metadata or {}
        sample_id = str(meta.get("snapshot_id", "default"))
        key = compute_cache_key(
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            sample_id=sample_id,
            seed=self.seed,
            response_kind=response_model.__name__,
        )
        cached = self._read_cache(key)
        if cached is not None:
            self.last_envelope = cached
            self.last_reasoning_content = cached.reasoning_content
            if self.ledger is not None:
                self.ledger.record_response(cached, role=self.role)
            return response_model.model_validate_json(extract_json_payload(cached.content))

        parsed = self.inner.complete_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            metadata=metadata,
        )
        env = LLMResponseEnvelope(
            provider=self.provider,
            model=self.model,
            content=parsed.model_dump_json(),
            reasoning_content=getattr(self.inner, "last_reasoning_content", None),
        )
        self._write_cache(key, env)
        self.last_envelope = env
        self.last_reasoning_content = env.reasoning_content
        if self.ledger is not None:
            self.ledger.record_response(env, role=self.role)
        return parsed

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        env = self._invoke_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=False,
            response_kind="text",
            metadata=metadata,
        )
        return env.content
