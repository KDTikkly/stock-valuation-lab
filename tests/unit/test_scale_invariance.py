"""Milestone 2 MANDATORY numerical scale-invariance & anti-leakage field-omission tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from valuation_lab.anonymizer.numerical import bucket_macro_rate, scale_financial_input
from valuation_lab.data.snapshot_store import load_snapshots_from_dir
from valuation_lab.schemas.valuation import DCFAssumptions, DriverDCFAssumptions
from valuation_lab.valuation import (
    compute_financial_ratios,
    run_dcf_from_input,
    run_driver_dcf_from_input,
    solve_reverse_dcf_from_input,
)

SCALE_FACTORS = [0.0137, 0.37, 1.0, 2.718281828, 17.5, 420.69]


@pytest.mark.parametrize("k", SCALE_FACTORS)
def test_dcf_driver_dcf_and_reverse_dcf_strictly_invariant_to_k(k: float) -> None:
    """For any constant k, ratios (<1e-9), DCF/Driver-DCF upside & Reverse DCF growth (<1e-6)."""
    snapshots = load_snapshots_from_dir(Path("data/fixtures"))
    assert len(snapshots) == 8

    direct_assumptions = DCFAssumptions(
        fcf_growth_rates=[0.08, 0.075, 0.07, 0.065, 0.06],
        wacc=0.09,
        terminal_growth=0.025,
    )

    for snap in snapshots:
        raw_ratios = compute_financial_ratios(snap.model_input)
        raw_dcf = run_dcf_from_input(snap.model_input, direct_assumptions)
        assert raw_ratios.fcf_conversion is not None
        driver_assumptions = DriverDCFAssumptions(
            revenue_growth_rates=[0.08, 0.07, 0.06, 0.05, 0.04],
            operating_margins=[raw_ratios.operating_margin] * 5,
            fcf_conversions=[raw_ratios.fcf_conversion] * 5,
            wacc=0.09,
            terminal_growth=0.025,
        )
        raw_driver_dcf = run_driver_dcf_from_input(snap.model_input, driver_assumptions)
        raw_rev = solve_reverse_dcf_from_input(
            snap.model_input, wacc=0.09, terminal_growth=0.025, forecast_years=5
        )

        scaled_input, used_k = scale_financial_input(snap, seed=42, scale_factor=k)
        assert abs(used_k - k) < 1e-12

        scaled_ratios = compute_financial_ratios(scaled_input)
        scaled_dcf = run_dcf_from_input(scaled_input, direct_assumptions)
        scaled_driver_dcf = run_driver_dcf_from_input(scaled_input, driver_assumptions)
        scaled_rev = solve_reverse_dcf_from_input(
            scaled_input, wacc=0.09, terminal_growth=0.025, forecast_years=5
        )

        # 1. All financial ratios & 3 drivers strictly invariant (< 1e-9)
        assert abs(raw_ratios.revenue_growth_yoy - scaled_ratios.revenue_growth_yoy) < 1e-9
        assert abs(raw_ratios.operating_margin - scaled_ratios.operating_margin) < 1e-9
        assert abs(raw_ratios.net_margin - scaled_ratios.net_margin) < 1e-9
        assert abs(raw_ratios.fcf_margin - scaled_ratios.fcf_margin) < 1e-9
        assert scaled_ratios.fcf_conversion is not None
        assert abs(raw_ratios.fcf_conversion - scaled_ratios.fcf_conversion) < 1e-9
        assert abs(raw_ratios.ev_to_revenue - scaled_ratios.ev_to_revenue) < 1e-9
        assert raw_ratios.ev_to_fcf is not None and scaled_ratios.ev_to_fcf is not None
        assert abs(raw_ratios.ev_to_fcf - scaled_ratios.ev_to_fcf) < 1e-9

        # 2. Direct DCF & 3-Driver DCF implied upside strictly invariant (< 1e-6)
        assert abs(raw_dcf.implied_upside - scaled_dcf.implied_upside) < 1e-6
        assert abs(raw_driver_dcf.implied_upside - scaled_driver_dcf.implied_upside) < 1e-6

        # 3. Total Equity Value scales linearly by exact factor k; share price is None in anon mode
        assert scaled_dcf.implied_share_price is None
        assert scaled_driver_dcf.implied_share_price is None
        assert abs((scaled_dcf.equity_value / raw_dcf.equity_value) - k) < 1e-9
        assert abs((scaled_driver_dcf.equity_value / raw_driver_dcf.equity_value) - k) < 1e-9

        # 4. Reverse DCF implied FCF growth strictly invariant (< 1e-6)
        assert abs(raw_rev.implied_fcf_growth - scaled_rev.implied_fcf_growth) < 1e-6


@pytest.mark.parametrize("seed", [7, 42, 2026])
def test_random_seed_scaling_hides_shares_share_price_and_exact_rate(seed: int) -> None:
    """AnonymizedModelInput must omit diluted_shares, share_price, exact 10Y rate, and years."""
    snapshots = load_snapshots_from_dir(Path("data/fixtures"))
    for snap in snapshots:
        scaled_input, k = scale_financial_input(snap, seed=seed)
        assert k <= 0.75 or k >= 1.35
        assert [r.period_label for r in scaled_input.history] == ["T-2", "T-1", "T"]

        dumped = scaled_input.model_dump()
        for rec in dumped["history"]:
            assert "diluted_shares" not in rec
            assert "fiscal_year" not in rec
            assert "period_end" not in rec
        assert "share_price" not in dumped["market_anchor"]
        assert "price_date" not in dumped["market_anchor"]
        assert "risk_free_rate_10y" not in dumped

        # Verify 50bps bucket contains the true 10Y rate without exposing exact daily decimal
        rf = snap.model_input.macro_context.risk_free_rate_10y
        bucket = bucket_macro_rate(rf)
        assert abs(bucket.midpoint_rate - rf) <= 0.0025 + 1e-9
        assert f"{rf * 100:.2f}%" not in bucket.bucket_label or rf * 100 % 0.5 == 0.0
