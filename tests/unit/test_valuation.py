"""Milestone 1 mandatory unit tests for deterministic DCF, 3-driver DCF, Reverse DCF, and ratios."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from valuation_lab.data.snapshot_store import load_snapshots_from_dir
from valuation_lab.schemas.financials import (
    FilingTextExcerpt,
    FinancialModelInput,
    FiscalYearRecord,
    MacroRateContext,
    MarketAnchor,
)
from valuation_lab.schemas.valuation import DCFAssumptions, DriverDCFAssumptions
from valuation_lab.valuation import (
    compute_financial_ratios,
    run_dcf,
    run_dcf_from_input,
    run_driver_dcf,
    run_driver_dcf_from_input,
    solve_reverse_dcf,
    solve_reverse_dcf_from_input,
)


def test_dcf_matches_analytical_hand_calculation() -> None:
    """Verify 2-stage direct FCF DCF against closed-form analytical solution within 1e-9."""
    assumptions = DCFAssumptions(
        fcf_growth_rates=[0.10, 0.10, 0.10],
        wacc=0.10,
        terminal_growth=0.02,
    )
    result = run_dcf(
        base_fcf=100.0,
        net_debt=75.0,
        anchor_market_cap=1200.0,
        assumptions=assumptions,
        diluted_shares=10.0,
    )
    assert abs(result.pv_explicit_fcf - 300.0) < 1e-9
    assert abs(result.pv_terminal_value - 1275.0) < 1e-9
    assert abs(result.enterprise_value - 1575.0) < 1e-9
    assert abs(result.equity_value - 1500.0) < 1e-9
    assert result.implied_share_price is not None
    assert abs(result.implied_share_price - 150.0) < 1e-9
    assert abs(result.implied_upside - 0.25) < 1e-9


def test_driver_dcf_matches_closed_form_and_total_equity_mode() -> None:
    """Verify 3-driver DCF (Revenue -> EBIT -> FCF) works without diluted_shares (Total Equity)."""
    # Base Revenue = 500, g_rev = 10% for 3y, op_margin = 25%, fcf_conversion = 80%
    # Year 1: Rev=550, EBIT=137.5, FCF=110 (matches base_fcf=100 growing 10% -> exact same EV!)
    driver_assumptions = DriverDCFAssumptions(
        revenue_growth_rates=[0.10, 0.10, 0.10],
        operating_margins=[0.25, 0.25, 0.25],
        fcf_conversions=[0.80, 0.80, 0.80],
        wacc=0.10,
        terminal_growth=0.02,
    )
    result = run_driver_dcf(
        base_revenue=500.0,
        net_debt=75.0,
        anchor_market_cap=1200.0,
        assumptions=driver_assumptions,
        diluted_shares=None,  # Total Equity Value mode (anonymized arm)
    )
    assert result.implied_share_price is None
    assert abs(result.pv_explicit_fcf - 300.0) < 1e-9
    assert abs(result.pv_terminal_value - 1275.0) < 1e-9
    assert abs(result.equity_value - 1500.0) < 1e-9
    assert abs(result.implied_upside - 0.25) < 1e-9
    assert driver_assumptions.t1_drivers.t1_revenue_growth == 0.10
    assert driver_assumptions.t1_drivers.t1_operating_margin == 0.25
    assert driver_assumptions.t1_drivers.t1_fcf_conversion == 0.80


@pytest.mark.parametrize("true_growth", [-0.05, 0.03, 0.08, 0.18])
def test_reverse_dcf_roundtrip_recovers_exact_growth(true_growth: float) -> None:
    """Verify ReverseDCF(DCF(g_true)) == g_true within 1e-6 at Total Equity level."""
    wacc = 0.09
    terminal_growth = 0.025
    forecast_years = 5
    dcf_res = run_dcf(
        base_fcf=50_000.0,
        net_debt=120_000.0,
        anchor_market_cap=800_000.0,
        assumptions=DCFAssumptions(
            fcf_growth_rates=[true_growth] * forecast_years,
            wacc=wacc,
            terminal_growth=terminal_growth,
        ),
    )
    rev_res = solve_reverse_dcf(
        base_fcf=50_000.0,
        net_debt=120_000.0,
        target_equity_value=dcf_res.equity_value,
        wacc=wacc,
        terminal_growth=terminal_growth,
        forecast_years=forecast_years,
    )
    assert abs(rev_res.implied_fcf_growth - true_growth) < 1e-6
    assert rev_res.pricing_error < 1e-9


def test_ratios_explicit_non_positive_ebit_guard() -> None:
    """When EBIT <= 0, fcf_conversion must be None and flagged 'non_positive_ebit'."""
    loss_input = FinancialModelInput(
        history=[
            FiscalYearRecord(
                fiscal_year=2022,
                period_end=date(2022, 12, 31),
                revenue=100.0,
                operating_income=5.0,
                net_income=2.0,
                operating_cash_flow=10.0,
                capex=3.0,
                cash_and_equivalents=20.0,
                total_debt=10.0,
                diluted_shares=10.0,
            ),
            FiscalYearRecord(
                fiscal_year=2023,
                period_end=date(2023, 12, 31),
                revenue=90.0,
                operating_income=-4.0,
                net_income=-6.0,
                operating_cash_flow=2.0,
                capex=5.0,
                cash_and_equivalents=15.0,
                total_debt=12.0,
                diluted_shares=10.0,
            ),
        ],
        market_anchor=MarketAnchor(
            price_date=date(2024, 2, 15),
            share_price=8.0,
            market_cap=80.0,
            enterprise_value=77.0,
        ),
        macro_context=MacroRateContext(rate_date=date(2024, 2, 15), risk_free_rate_10y=0.042),
        filing_text=FilingTextExcerpt(business_summary="Loss firm.", mda_summary="Negative EBIT."),
    )
    ratios = compute_financial_ratios(loss_input)
    assert ratios.fcf_conversion is None
    assert ratios.fcf_conversion_flag == "non_positive_ebit"


def test_dcf_guardrails_reject_invalid_parameters() -> None:
    """Verify g >= WACC, mismatched driver lengths, and non-positive base values are rejected."""
    with pytest.raises(ValidationError):
        DCFAssumptions(fcf_growth_rates=[0.05] * 5, wacc=0.08, terminal_growth=0.08)

    with pytest.raises(ValidationError):
        DriverDCFAssumptions(
            revenue_growth_rates=[0.05, 0.05],
            operating_margins=[0.20],
            fcf_conversions=[0.80, 0.80],
            wacc=0.09,
            terminal_growth=0.025,
        )

    valid_assumptions = DCFAssumptions(
        fcf_growth_rates=[0.05] * 5, wacc=0.09, terminal_growth=0.025
    )
    with pytest.raises(ValueError, match="base_fcf"):
        run_dcf(
            base_fcf=-10.0,
            net_debt=0.0,
            anchor_market_cap=1000.0,
            assumptions=valid_assumptions,
        )


def test_valuation_runs_on_all_bundled_fixtures() -> None:
    """Verify ratios, direct DCF, 3-driver DCF, and Reverse DCF succeed on all 8 fixtures."""
    snapshots = load_snapshots_from_dir(Path("data/fixtures"))
    assert len(snapshots) == 8

    direct_assumptions = DCFAssumptions(
        fcf_growth_rates=[0.07] * 5, wacc=0.09, terminal_growth=0.025
    )
    for snap in snapshots:
        ratios = compute_financial_ratios(snap.model_input)
        assert ratios.operating_margin > 0
        assert ratios.fcf_conversion is not None
        assert ratios.fcf_conversion_flag == "valid"

        dcf_res = run_dcf_from_input(snap.model_input, direct_assumptions)
        assert dcf_res.equity_value > 0

        driver_assumptions = DriverDCFAssumptions(
            revenue_growth_rates=[0.07] * 5,
            operating_margins=[ratios.operating_margin] * 5,
            fcf_conversions=[ratios.fcf_conversion] * 5,
            wacc=0.09,
            terminal_growth=0.025,
        )
        driver_res = run_driver_dcf_from_input(snap.model_input, driver_assumptions)
        assert driver_res.equity_value > 0

        rev_res = solve_reverse_dcf_from_input(
            snap.model_input, wacc=0.09, terminal_growth=0.025, forecast_years=5
        )
        assert rev_res.pricing_error < 1e-6
