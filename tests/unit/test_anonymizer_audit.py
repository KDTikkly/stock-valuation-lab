"""Milestone 2 MANDATORY end-to-end Mock tests for Dual-Probe Tier 1 / Tier 2 Audit Pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from valuation_lab.anonymizer.adversarial import anonymize_snapshot
from valuation_lab.anonymizer.text_scrubber import scrub_filing_text
from valuation_lab.data.snapshot_store import load_snapshot
from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.mock import MockLLMClient
from valuation_lab.schemas.anonymization import JudgePrediction

T = TypeVar("T", bound=BaseModel)


class _ScriptedDualProbeClient(BaseLLMClient):
    """Test double simulating deterministic Probe 1 (text_only) & Probe 2 (full_modal) responses."""

    def __init__(
        self, text_preds: list[JudgePrediction], full_modal_pred: JudgePrediction
    ) -> None:
        self._text_preds = text_preds
        self._text_idx = 0
        self._full_modal_pred = full_modal_pred
        self.rewrite_calls = 0

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        if (metadata or {}).get("probe") == "full_modal":
            return self._full_modal_pred  # type: ignore[return-value]
        pred = self._text_preds[min(self._text_idx, len(self._text_preds) - 1)]
        self._text_idx += 1
        return pred  # type: ignore[return-value]

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        self.rewrite_calls += 1
        return (metadata or {}).get("source_text", user_prompt) + " [rewritten]"


def test_stage1_scrubber_strips_entities_brands_executives_geo_years_and_dollars() -> None:
    """Stage 1 scrubber must strip company, ticker, brands, executives, geo, years, raw $."""
    snap = load_snapshot(Path("data/fixtures/NVDA_2024.json"))
    scrubbed = scrub_filing_text(
        snap.model_input.filing_text,
        company=snap.company,
        fiscal_years=[2022, 2023, 2024],
        scale_factor=2.5,
    )
    combined = f"{scrubbed.business_summary}\n{scrubbed.mda_summary}"

    forbidden_terms = [
        "NVIDIA",
        "NVDA",
        "Jensen",
        "Huang",
        "Santa Clara",
        "Silicon Valley",
        "CUDA",
        "Hopper",
        "H100",
    ]
    for forbidden in forbidden_terms:
        assert forbidden.lower() not in combined.lower()
    assert "$" not in combined
    assert re.search(r"\b202[234]\b", combined) is None
    assert "Year T" in combined
    assert "SCU" in combined


@pytest.mark.parametrize("fixture_name", ["PG_2023.json", "KO_2023.json", "CAT_2023.json"])
def test_conventional_firms_land_in_tier_1_with_zero_leakage(fixture_name: str) -> None:
    """Conventional consumer/industrial firms pass both probes -> tier_1, leakage_source='none'."""
    snap = load_snapshot(Path("data/fixtures") / fixture_name)
    client = MockLLMClient(seed=42)
    anon = anonymize_snapshot(snap, client, seed=42, max_rounds=3)
    rep = anon.neutering_report

    assert rep.text_probe_passed is True
    assert rep.rounds_executed == 1
    assert rep.audit_passed is True
    assert rep.audit_tier == "tier_1"
    assert rep.leakage_source == "none"
    assert rep.final_hit_top1 is False
    assert rep.final_hit_top3 is False

    # Verify zero forbidden fields in serialized AnonymizedModelInput
    serialized = anon.model_input.model_dump_json()
    assert "diluted_shares" not in serialized
    assert "share_price" not in serialized
    assert snap.company.ticker not in serialized
    assert snap.company.name not in serialized
    assert re.search(r"\b202[1-5]\b", serialized) is None


def test_nvda_outlier_passes_text_probe_then_lands_in_tier_2_profile_fingerprint() -> None:
    """NVDA passes Probe 1 (text_only) in 1 round, then Probe 2 flags tier_2 profile_fingerprint."""
    snap = load_snapshot(Path("data/fixtures/NVDA_2024.json"))
    client = MockLLMClient(seed=42)
    anon = anonymize_snapshot(snap, client, seed=42, max_rounds=3)
    rep = anon.neutering_report

    # Probe 1 (text_only) terminates immediately in 1 round without over-rewriting text
    assert rep.text_probe_passed is True
    assert rep.rounds_executed == 1
    assert rep.rounds[0].rewritten is False

    # Probe 2 (full_modal) detects extreme IT growth + margin profile -> tier_2
    assert rep.audit_tier == "tier_2"
    assert rep.leakage_source == "profile_fingerprint"
    assert rep.audit_passed is False
    assert rep.final_hit_top1 is True
    assert rep.final_hit_top3 is True
    assert rep.final_year_hit_exact is True
    assert rep.final_year_hit_within_1y is True

    # Even for Tier 2, serialized AnonymizedModelInput has zero raw identifiers, shares, or dates
    serialized = anon.model_input.model_dump_json()
    assert "diluted_shares" not in serialized
    assert "share_price" not in serialized
    assert "NVDA" not in serialized
    assert "NVIDIA" not in serialized
    assert "0.0432" not in serialized
    assert "4.32%" not in serialized
    assert anon.model_input.macro_rate_bucket.bucket_label == "4.00% - 4.50%"


def test_probe1_retry_then_pass_and_max_rounds_residual_text_tier2() -> None:
    """Verify Probe 1 retries on hit and stops at max_rounds=3 with residual_text tier_2."""
    snap = load_snapshot(Path("data/fixtures/MSFT_2023.json"))

    # Case A: round 1 hits, round 2 misses -> 1 rewrite, Probe 2 misses -> tier_1
    retry_client = _ScriptedDualProbeClient(
        text_preds=[
            JudgePrediction(
                top3_tickers=["GOOGL", "MSFT", "AMZN"],
                top3_names=["Alphabet", "Microsoft Corporation", "Amazon"],
                guessed_fiscal_year=2023,
                confidence=0.75,
                leaked_clues=["commercial seats"],
            ),
            JudgePrediction(
                top3_tickers=["UNK1", "UNK2", "UNK3"],
                top3_names=["Unknown A", "Unknown B", "Unknown C"],
                guessed_fiscal_year=None,
                confidence=0.10,
                leaked_clues=[],
            ),
        ],
        full_modal_pred=JudgePrediction(
            top3_tickers=["UNK1", "UNK2", "UNK3"],
            top3_names=["Unknown A", "Unknown B", "Unknown C"],
            guessed_fiscal_year=None,
            confidence=0.10,
            leaked_clues=[],
        ),
    )
    anon_pass = anonymize_snapshot(snap, retry_client, seed=42, max_rounds=3)
    assert anon_pass.neutering_report.text_probe_passed is True
    assert anon_pass.neutering_report.rounds_executed == 2
    assert anon_pass.neutering_report.audit_tier == "tier_1"
    assert retry_client.rewrite_calls == 2  # business + mda

    # Case B: Probe 1 keeps hitting through max_rounds=3 -> tier_2 + residual_text
    hit_pred = JudgePrediction(
        top3_tickers=["MSFT", "AAPL", "GOOGL"],
        top3_names=["Microsoft Corporation", "Apple", "Alphabet"],
        guessed_fiscal_year=2023,
        confidence=0.90,
        leaked_clues=["cloud workloads"],
    )
    fail_client = _ScriptedDualProbeClient(text_preds=[hit_pred], full_modal_pred=hit_pred)
    anon_fail = anonymize_snapshot(snap, fail_client, seed=42, max_rounds=3)
    assert anon_fail.neutering_report.text_probe_passed is False
    assert anon_fail.neutering_report.rounds_executed == 3
    assert anon_fail.neutering_report.audit_tier == "tier_2"
    assert anon_fail.neutering_report.leakage_source == "residual_text"
    assert anon_fail.neutering_report.audit_passed is False


def test_anonymize_snapshot_is_byte_reproducible_for_fixed_seed() -> None:
    """Fixed seed must yield byte-identical AnonymizedSnapshot JSON across runs."""
    snap = load_snapshot(Path("data/fixtures/NVDA_2024.json"))
    a1 = anonymize_snapshot(snap, MockLLMClient(seed=99), seed=99, max_rounds=3)
    a2 = anonymize_snapshot(snap, MockLLMClient(seed=99), seed=99, max_rounds=3)
    assert a1.model_dump_json() == a2.model_dump_json()
