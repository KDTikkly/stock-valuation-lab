"""Milestone 2.1 mandatory unit tests for 10-K prose monetary scaling & per-share redaction."""

from __future__ import annotations

import pytest

from valuation_lab.anonymizer.text_scrubber import scrub_text_block
from valuation_lab.schemas.financials import CompanyIdentity


def _sample_company() -> CompanyIdentity:
    return CompanyIdentity(
        ticker="NVDA",
        cik="0001045810",
        name="NVIDIA Corporation",
        sector="Information Technology",
        sector_etf="XLK",
        brand_terms=["Hopper", "Blackwell", "CUDA"],
        executive_terms=["Jensen Huang"],
        geo_terms=["Santa Clara"],
    )


@pytest.mark.parametrize("k", [0.25, 2.0, 3.5])
def test_prose_total_dollar_variants_scaled_uniformly_with_zero_raw_dollars(k: float) -> None:
    """All prose total-dollar formats ($B, USD, accounting negative, ranges, written) scale by k."""
    text = (
        "In fiscal 2024, total revenue reached $100.0 billion (or $100.0B), "
        "operating expense adjustments were $(2.0) billion, CapEx guidance was "
        "$10.0 to $12.0 billion, international sales were USD 40.0 billion, "
        "and cash reserves totaled 20.0 billion U.S. dollars."
    )
    scrubbed = scrub_text_block(
        text, company=_sample_company(), fiscal_years=[2022, 2023, 2024], scale_factor=k
    )

    # Zero raw dollar signs or unscaled currency references remain
    assert "$" not in scrubbed
    assert "USD" not in scrubbed
    assert "dollars" not in scrubbed.lower()

    # Exact scaled SCU values appear in prose
    assert f"SCU {100.0 * k:,.1f} billion" in scrubbed
    assert f"SCU {100.0 * k:,.1f} B" in scrubbed
    assert f"SCU (-{2.0 * k:,.1f}) billion" in scrubbed
    assert f"SCU {10.0 * k:,.1f} to SCU {12.0 * k:,.1f} billion" in scrubbed
    assert f"SCU {40.0 * k:,.1f} billion" in scrubbed
    assert f"SCU {20.0 * k:,.1f} billion" in scrubbed


def test_mixed_sentence_redacts_per_share_and_share_counts_before_scu_scaling() -> None:
    """Mixed sentence with total $, EPS, per-share price/dividend, and share count.

    Per-share figures and share counts MUST be hard-redacted strictly BEFORE total-dollar SCU
    scaling so neither raw nor scaled per-share/share-count fingerprints leak.
    """
    text = (
        "In fiscal 2024, NVIDIA Corporation generated $60.9 billion in revenue and "
        "diluted EPS of $11.93 ($11.93 per diluted share) across 24.9 billion diluted shares "
        "while paying a quarterly dividend of $0.04 per share and repurchasing $9.5 billion "
        "of stock at an average price of $67.47 per share."
    )
    k = 2.0
    scrubbed = scrub_text_block(
        text, company=_sample_company(), fiscal_years=[2022, 2023, 2024], scale_factor=k
    )

    # Total dollar figures are scaled accurately by k=2.0
    assert "SCU 121.8 billion" in scrubbed
    assert "SCU 19.0 billion" in scrubbed

    # Per-share & share-count figures are hard-redacted (NOT scaled to SCU!)
    assert "[REDACTED PER-SHARE]" in scrubbed
    assert "[REDACTED SHARE COUNT]" in scrubbed
    for leaked in ["11.93", "23.86", "24.9", "49.8", "0.04", "0.08", "67.47", "134.94", "60.9"]:
        assert leaked not in scrubbed
    assert "$" not in scrubbed
    assert "NVIDIA" not in scrubbed
    assert "2024" not in scrubbed
