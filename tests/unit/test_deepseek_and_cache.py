"""Milestone 2.2 unit tests for DeepSeek adapter, disk cache, cost ledger, & judge decoupling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from pydantic import BaseModel

from valuation_lab.experiments.runner import load_experiment_config, run_experiment
from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.cache import CachedLLMClient, extract_json_payload
from valuation_lab.llm.cost import CostLedger
from valuation_lab.llm.mock import MockLLMClient
from valuation_lab.llm.providers import DeepSeekLLMClient
from valuation_lab.schemas.experiment import PureLLMValuationOutput
from valuation_lab.schemas.valuation import DriverDCFAssumptions

T = TypeVar("T", bound=BaseModel)


def _valid_pure_llm_json() -> str:
    return json.dumps(
        {
            "estimated_equity_value": 1_500_000_000.0,
            "estimated_upside": 0.12,
            "t1_drivers": {
                "t1_revenue_growth": 0.08,
                "t1_operating_margin": 0.25,
                "t1_fcf_conversion": 0.82,
            },
            "rationale": "Solid margin profile.",
        }
    )


def test_extract_json_payload_handles_markdown_fences_and_surrounding_prose() -> None:
    """Parser must robustly extract JSON from Markdown fences and prose-wrapped responses."""
    raw_fenced = f"Here is my structured valuation:\n```json\n{_valid_pure_llm_json()}\n```\nDone."
    parsed = PureLLMValuationOutput.model_validate_json(extract_json_payload(raw_fenced))
    assert parsed.estimated_equity_value == 1_500_000_000.0
    assert parsed.t1_drivers.t1_revenue_growth == 0.08

    raw_prose = f"Sure! Output: {_valid_pure_llm_json()} Hope that helps."
    parsed2 = PureLLMValuationOutput.model_validate_json(extract_json_payload(raw_prose))
    assert parsed2.estimated_upside == 0.12


def test_deepseek_reasoner_omits_temperature_and_captures_reasoning_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """deepseek-reasoner must omit temperature/response_format & preserve reasoning_content."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-deepseek-key"
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": f"```json\n{_valid_pure_llm_json()}\n```",
                            "reasoning_content": "Step 1: check margins. Step 2: value equity.",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 300,
                    "completion_tokens_details": {"reasoning_tokens": 180},
                },
            },
        )

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as http_client:
        client = DeepSeekLLMClient(
            model="deepseek-reasoner", temperature=0.3, http_client=http_client
        )
        out = client.complete_structured(
            system_prompt="Value this company.",
            user_prompt="Revenue 100M.",
            response_model=PureLLMValuationOutput,
        )

    assert len(seen_payloads) == 1
    assert "temperature" not in seen_payloads[0]
    assert "response_format" not in seen_payloads[0]
    assert out.estimated_equity_value == 1_500_000_000.0
    assert client.last_reasoning_content == "Step 1: check margins. Step 2: value equity."


def test_cached_llm_client_hits_cache_respects_temperature_and_skips_429_5xx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache hits avoid repeat HTTP/cost; temperature changes key; 429/500 are never cached."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    call_count = 0
    fail_once = {"should_fail": True}

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if fail_once["should_fail"]:
            fail_once["should_fail"] = False
            return httpx.Response(429, json={"error": "rate_limit_exceeded"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": _valid_pure_llm_json()}}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 500},
            },
        )

    transport = httpx.MockTransport(_handler)
    ledger = CostLedger()

    with httpx.Client(transport=transport) as http_client:
        inner_t0 = DeepSeekLLMClient(
            model="deepseek-chat", temperature=0.0, http_client=http_client
        )
        cached_t0 = CachedLLMClient(
            inner_t0,
            provider="deepseek",
            model="deepseek-chat",
            temperature=0.0,
            seed=42,
            cache_dir=tmp_path,
            ledger=ledger,
            role="eval",
        )

        # 1. Transient 429 raises and MUST NOT write any cache file
        with pytest.raises(httpx.HTTPStatusError):
            cached_t0.complete_structured(
                system_prompt="sys",
                user_prompt="usr",
                response_model=PureLLMValuationOutput,
                metadata={"snapshot_id": "AAPL_2023"},
            )
        assert list(tmp_path.glob("*.json")) == []
        assert call_count == 1

        # 2. Retry succeeds -> writes cache & records 1 miss + USD cost
        res1 = cached_t0.complete_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=PureLLMValuationOutput,
            metadata={"snapshot_id": "AAPL_2023"},
        )
        assert call_count == 2
        assert ledger.cache_misses == 1
        assert ledger.cache_hits == 0
        cost_after_first = ledger.estimated_usd_cost
        assert cost_after_first > 0

        # 3. Identical call hits cache -> zero extra HTTP calls, zero extra USD cost
        res2 = cached_t0.complete_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=PureLLMValuationOutput,
            metadata={"snapshot_id": "AAPL_2023"},
        )
        assert call_count == 2
        assert ledger.cache_hits == 1
        assert ledger.estimated_usd_cost == cost_after_first
        assert res1.model_dump() == res2.model_dump()

        # 4. Different inference param (temperature=0.7) -> distinct cache key -> cache miss
        inner_t07 = DeepSeekLLMClient(
            model="deepseek-chat", temperature=0.7, http_client=http_client
        )
        cached_t07 = CachedLLMClient(
            inner_t07,
            provider="deepseek",
            model="deepseek-chat",
            temperature=0.7,
            seed=42,
            cache_dir=tmp_path,
            ledger=ledger,
            role="eval",
        )
        cached_t07.complete_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=PureLLMValuationOutput,
            metadata={"snapshot_id": "AAPL_2023"},
        )
        assert call_count == 3
        assert ledger.cache_misses == 2


class _FailingEvalClient(BaseLLMClient):
    """Test double simulating malformed JSON for Pure LLM and invalid DCF (g >= WACC) for NS."""

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        if response_model is PureLLMValuationOutput:
            # Malformed JSON -> parse_failed
            return response_model.model_validate_json("NOT VALID JSON")
        if response_model is DriverDCFAssumptions:
            # Illegal DCF: terminal_growth >= wacc -> invalid_dcf
            return DriverDCFAssumptions(
                revenue_growth_rates=[0.05] * 5,
                operating_margins=[0.20] * 5,
                fcf_conversions=[0.80] * 5,
                wacc=0.05,
                terminal_growth=0.06,
            )  # type: ignore[return-value]
        raise NotImplementedError

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        return "text"


def test_runner_records_parse_failure_and_invalid_dcf_rates_without_aborting(
    tmp_path: Path,
) -> None:
    """Malformed JSON & illegal DCF assumptions must not crash runner and must populate rates."""
    cfg = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg.output_dir = str(tmp_path / "runs")
    cfg.cache_dir = str(tmp_path / "cache")
    cfg.arms.valuation_modes = ["pure_llm", "neuro_symbolic"]

    ledger = CostLedger()
    records, report, run_dir = run_experiment(
        cfg,
        judge_client=MockLLMClient(seed=42),
        eval_client=_FailingEvalClient(),
        ledger=ledger,
    )
    assert len(records) == 32
    assert (run_dir / "cost_ledger.json").exists()

    pure_raw = next(
        m
        for m in report.overall_metrics
        if m.input_mode == "raw" and m.valuation_mode == "pure_llm"
    )
    ns_raw = next(
        m
        for m in report.overall_metrics
        if m.input_mode == "raw" and m.valuation_mode == "neuro_symbolic"
    )
    assert pure_raw.parse_failure_rate == 1.0
    assert pure_raw.invalid_dcf_rate == 0.0
    assert ns_raw.invalid_dcf_rate == 1.0
    assert ledger.parse_failures == 16
    assert ledger.invalid_dcf_count == 16


def test_decoupled_judge_and_eval_llms_share_identical_tiers_and_pilot_config_validates(
    tmp_path: Path,
) -> None:
    """Different eval_llms paired with the same judge_llm share identical Tiers & scale factors."""
    pilot_cfg = load_experiment_config("configs/exp_2x2_deepseek_pilot.yaml")
    assert pilot_cfg.resolved_judge_llm.provider == "deepseek"
    assert pilot_cfg.resolved_eval_llm.model == "deepseek-chat"

    cfg_a = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg_a.output_dir = str(tmp_path / "run_a")
    cfg_b = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg_b.output_dir = str(tmp_path / "run_b")

    recs_a, _, _ = run_experiment(
        cfg_a, judge_client=MockLLMClient(seed=42), eval_client=MockLLMClient(seed=101)
    )
    recs_b, _, _ = run_experiment(
        cfg_b, judge_client=MockLLMClient(seed=42), eval_client=MockLLMClient(seed=202)
    )

    tiers_a = {(r.snapshot_id, r.snapshot_audit_tier, r.scale_factor) for r in recs_a}
    tiers_b = {(r.snapshot_id, r.snapshot_audit_tier, r.scale_factor) for r in recs_b}
    assert tiers_a == tiers_b
