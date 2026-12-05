"""Milestone 2.3 mandatory unit tests for NaiveExtrapolationDCF & exact Leakage Gap == 0.0."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from valuation_lab.anonymizer.numerical import scale_financial_input
from valuation_lab.data.snapshot_store import load_snapshot, load_snapshots_from_dir
from valuation_lab.experiments.runner import load_experiment_config, run_experiment
from valuation_lab.llm.mock import MockLLMClient
from valuation_lab.schemas.financials import (
    FilingTextExcerpt,
    FinancialModelInput,
    FiscalYearRecord,
    MacroRateContext,
    MarketAnchor,
)
from valuation_lab.valuation.baselines import NaiveExtrapolationDCF


def test_naive_baseline_clamps_nvda_hypergrowth_and_linearly_fades_to_terminal_growth() -> None:
    """Year-1 revenue growth must be clamped to [-0.15, 0.35] and fade linearly to g_inf."""
    snap = load_snapshot(Path("data/fixtures/NVDA_2024.json"))
    baseline = NaiveExtrapolationDCF(forecast_years=5, wacc=0.09, terminal_growth=0.025)
    assumptions, dcf_res = baseline.evaluate(snap.model_input)

    # NVDA_2024 historical mean YoY growth (~63%) must be clamped to 0.35 in Year 1
    assert abs(assumptions.revenue_growth_rates[0] - 0.35) < 1e-12
    # Linear fade steps: 0.35, 0.285, 0.220, 0.155, 0.090 -> converging toward 0.025
    expected = [0.35 + (0.025 - 0.35) * (i / 5) for i in range(5)]
    for actual, exp in zip(assumptions.revenue_growth_rates, expected, strict=True):
        assert abs(actual - exp) < 1e-12
    assert dcf_res.equity_value > 0


@pytest.mark.parametrize("k", [0.0137, 0.37, 2.718281828, 420.69])
def test_naive_baseline_strictly_scale_invariant_across_all_fixtures(k: float) -> None:
    """Under any scaling constant k, Raw vs Anonymized predictions & upside diff < 1e-9."""
    snapshots = load_snapshots_from_dir(Path("data/fixtures"))
    baseline = NaiveExtrapolationDCF(forecast_years=5, wacc=0.09, terminal_growth=0.025)

    for snap in snapshots:
        raw_assump, raw_dcf = baseline.evaluate(snap.model_input)
        anon_input, _ = scale_financial_input(snap, seed=42, scale_factor=k)
        anon_assump, anon_dcf = baseline.evaluate(anon_input)

        assert (
            abs(raw_assump.t1_drivers.t1_revenue_growth - anon_assump.t1_drivers.t1_revenue_growth)
            < 1e-12
        )
        assert (
            abs(
                raw_assump.t1_drivers.t1_operating_margin
                - anon_assump.t1_drivers.t1_operating_margin
            )
            < 1e-12
        )
        assert (
            abs(
                raw_assump.t1_drivers.t1_fcf_conversion
                - anon_assump.t1_drivers.t1_fcf_conversion
            )
            < 1e-12
        )
        assert abs(raw_dcf.implied_upside - anon_dcf.implied_upside) < 1e-9
        assert abs((anon_dcf.equity_value / raw_dcf.equity_value) - k) < 1e-9


def test_naive_baseline_end_to_end_leakage_gap_is_exactly_zero(tmp_path: Path) -> None:
    """End-to-end EvalReport must show naive_dcf Leakage Gap == 0.0 (< 1e-12) in every stratum."""
    cfg = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg.output_dir = str(tmp_path / "runs")
    cfg.arms.valuation_modes = ["naive_dcf"]

    records, report, _ = run_experiment(cfg, llm_client=MockLLMClient(seed=42))
    assert len(records) == 16  # 8 fixtures × 2 input_modes

    naive_gaps = [g for g in report.leakage_gaps if g.valuation_mode == "naive_dcf"]
    assert len(naive_gaps) >= 3  # overall, tier_1, tier_2, in_cutoff, post_cutoff

    for gap in naive_gaps:
        if gap.valuation_mape_leakage_gap is not None:
            assert abs(gap.valuation_mape_leakage_gap) < 1e-12
        if gap.t1_rev_growth_mae_leakage_gap is not None:
            assert abs(gap.t1_rev_growth_mae_leakage_gap) < 1e-12
        if gap.rank_ic_12m_leakage_gap is not None:
            assert abs(gap.rank_ic_12m_leakage_gap) < 1e-12


def test_naive_baseline_handles_non_positive_ebit_gracefully() -> None:
    """Loss-making firms with EBIT <= 0 across all years must fall back cleanly without crashing."""
    loss_input = FinancialModelInput(
        history=[
            FiscalYearRecord(
                fiscal_year=2022,
                period_end=date(2022, 12, 31),
                revenue=100.0,
                operating_income=-5.0,
                net_income=-8.0,
                operating_cash_flow=-2.0,
                capex=3.0,
                cash_and_equivalents=50.0,
                total_debt=10.0,
                diluted_shares=10.0,
            ),
            FiscalYearRecord(
                fiscal_year=2023,
                period_end=date(2023, 12, 31),
                revenue=80.0,
                operating_income=-10.0,
                net_income=-12.0,
                operating_cash_flow=-4.0,
                capex=2.0,
                cash_and_equivalents=45.0,
                total_debt=10.0,
                diluted_shares=10.0,
            ),
        ],
        market_anchor=MarketAnchor(
            price_date=date(2024, 2, 15),
            share_price=12.0,
            market_cap=120.0,
            enterprise_value=85.0,
        ),
        macro_context=MacroRateContext(rate_date=date(2024, 2, 15), risk_free_rate_10y=0.042),
        filing_text=FilingTextExcerpt(business_summary="Loss firm.", mda_summary="Negative EBIT."),
    )
    baseline = NaiveExtrapolationDCF(fallback_fcf_conversion=0.70)
    assumptions, dcf_res = baseline.evaluate(loss_input)

    # -20% historical revenue decline clamped to floor -15%
    assert abs(assumptions.revenue_growth_rates[0] - (-0.15)) < 1e-12
    assert abs(assumptions.operating_margins[0] - 0.02) < 1e-12
    assert abs(assumptions.fcf_conversions[0] - 0.70) < 1e-12
    assert dcf_res.equity_value > 0
