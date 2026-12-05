"""Token usage, USD cost ledger, and failure-rate accounting for live LLM experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Approximate USD per 1M tokens (input, output) for cost ledger estimation.
# Users may override via custom_pricing when instantiating CostLedger.
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


class LLMResponseEnvelope(BaseModel):
    """Normalized raw LLM response carrying content, optional reasoning_content, and token usage."""

    provider: str
    model: str
    content: str
    reasoning_content: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_hit: bool = False


class RoleCostBreakdown(BaseModel):
    """Per-role (judge vs. eval) usage and cost breakdown."""

    total_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_usd_cost: float = 0.0


class CostLedger(BaseModel):
    """Cumulative experiment cost, cache hit rate, and structured failure ledger."""

    total_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_usd_cost: float = 0.0
    parse_failures: int = 0
    invalid_dcf_count: int = 0
    by_role: dict[str, RoleCostBreakdown] = Field(default_factory=dict)

    def estimate_call_cost(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        pricing: dict[str, tuple[float, float]] | None = None,
    ) -> float:
        """Estimate USD cost for a single uncached API call."""
        table = pricing or DEFAULT_MODEL_PRICING_PER_1M
        key = model.lower()
        if key.startswith("mock"):
            return 0.0
        rates = table.get(key)
        if rates is None:
            for k_name, v_rates in table.items():
                if k_name in key:
                    rates = v_rates
                    break
        if rates is None:
            return 0.0
        in_rate, out_rate = rates
        return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0

    def record_response(
        self,
        envelope: LLMResponseEnvelope,
        *,
        role: str = "eval",
        pricing: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """Record a single LLM call (cached hits add zero incremental USD cost)."""
        self.total_calls += 1
        role_bucket = self.by_role.setdefault(role, RoleCostBreakdown())
        role_bucket.total_calls += 1

        if envelope.cached_hit:
            self.cache_hits += 1
            role_bucket.cache_hits += 1
            return

        self.cache_misses += 1
        role_bucket.cache_misses += 1

        self.prompt_tokens += envelope.prompt_tokens
        self.completion_tokens += envelope.completion_tokens
        self.reasoning_tokens += envelope.reasoning_tokens

        role_bucket.prompt_tokens += envelope.prompt_tokens
        role_bucket.completion_tokens += envelope.completion_tokens
        role_bucket.reasoning_tokens += envelope.reasoning_tokens

        cost = self.estimate_call_cost(
            envelope.model,
            envelope.prompt_tokens,
            envelope.completion_tokens,
            pricing=pricing,
        )
        self.estimated_usd_cost = round(self.estimated_usd_cost + cost, 8)
        role_bucket.estimated_usd_cost = round(role_bucket.estimated_usd_cost + cost, 8)

    def record_parse_failure(self) -> None:
        self.parse_failures += 1

    def record_invalid_dcf(self) -> None:
        self.invalid_dcf_count += 1

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.model_dump(), indent=2), encoding="utf-8"
        )
        return out_path

    def summary_dict(self) -> dict[str, Any]:
        return self.model_dump()
