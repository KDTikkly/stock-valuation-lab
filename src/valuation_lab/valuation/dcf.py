"""Pure Python deterministic two-stage FCFF DCF engine (direct FCF & three-driver closure)."""

from __future__ import annotations

from valuation_lab.schemas.anonymization import AnonymizedModelInput
from valuation_lab.schemas.financials import FinancialModelInput
from valuation_lab.schemas.valuation import DCFAssumptions, DCFResult, DriverDCFAssumptions


def _discount_fcf_series(
    *,
    projected_fcfs: list[float],
    wacc: float,
    terminal_growth: float,
    net_debt: float,
    anchor_market_cap: float,
    diluted_shares: float | None = None,
    projected_revenues: list[float] | None = None,
    projected_ebits: list[float] | None = None,
) -> DCFResult:
    if not projected_fcfs:
        raise ValueError("projected_fcfs must be non-empty.")
    if anchor_market_cap <= 0:
        raise ValueError(f"anchor_market_cap must be strictly positive, got {anchor_market_cap}.")
    if terminal_growth >= wacc:
        raise ValueError(f"terminal_growth ({terminal_growth}) must be < wacc ({wacc}).")
    if diluted_shares is not None and diluted_shares <= 0:
        raise ValueError(f"diluted_shares must be strictly positive, got {diluted_shares}.")

    discounted_fcfs = [
        fcf / ((1.0 + wacc) ** year_idx)
        for year_idx, fcf in enumerate(projected_fcfs, start=1)
    ]
    pv_explicit_fcf = sum(discounted_fcfs)
    n_years = len(projected_fcfs)
    terminal_fcf = projected_fcfs[-1] * (1.0 + terminal_growth)
    terminal_value = terminal_fcf / (wacc - terminal_growth)
    pv_terminal_value = terminal_value / ((1.0 + wacc) ** n_years)

    enterprise_value = pv_explicit_fcf + pv_terminal_value
    equity_value = enterprise_value - net_debt
    implied_share_price = (equity_value / diluted_shares) if diluted_shares is not None else None
    implied_upside = (equity_value / anchor_market_cap) - 1.0

    return DCFResult(
        projected_revenues=projected_revenues,
        projected_ebits=projected_ebits,
        projected_fcfs=projected_fcfs,
        discounted_fcfs=discounted_fcfs,
        pv_explicit_fcf=pv_explicit_fcf,
        terminal_value=terminal_value,
        pv_terminal_value=pv_terminal_value,
        enterprise_value=enterprise_value,
        equity_value=equity_value,
        implied_share_price=implied_share_price,
        implied_upside=implied_upside,
    )


def run_dcf(
    *,
    base_fcf: float,
    net_debt: float,
    anchor_market_cap: float,
    assumptions: DCFAssumptions,
    diluted_shares: float | None = None,
) -> DCFResult:
    """Compute Total EV, Equity Value, and Implied Upside via direct FCF-growth 2-stage DCF."""
    if base_fcf <= 0:
        raise ValueError(f"base_fcf must be strictly positive for standard DCF, got {base_fcf}.")

    projected_fcfs: list[float] = []
    current_fcf = base_fcf
    for growth in assumptions.fcf_growth_rates:
        current_fcf = current_fcf * (1.0 + growth)
        projected_fcfs.append(current_fcf)

    return _discount_fcf_series(
        projected_fcfs=projected_fcfs,
        wacc=assumptions.wacc,
        terminal_growth=assumptions.terminal_growth,
        net_debt=net_debt,
        anchor_market_cap=anchor_market_cap,
        diluted_shares=diluted_shares,
    )


def run_driver_dcf(
    *,
    base_revenue: float,
    net_debt: float,
    anchor_market_cap: float,
    assumptions: DriverDCFAssumptions,
    diluted_shares: float | None = None,
) -> DCFResult:
    """Compute Total EV, Equity Value, and Implied Upside via three-driver closed-form DCF.

    Revenue_t = Revenue_{t-1} * (1 + g_rev_t)
    EBIT_t    = Revenue_t * operating_margin_t
    FCF_t     = EBIT_t * fcf_conversion_t
    """
    if base_revenue <= 0:
        raise ValueError(f"base_revenue must be strictly positive, got {base_revenue}.")

    projected_revenues: list[float] = []
    projected_ebits: list[float] = []
    projected_fcfs: list[float] = []

    current_rev = base_revenue
    for g_rev, op_m, fcf_c in zip(
        assumptions.revenue_growth_rates,
        assumptions.operating_margins,
        assumptions.fcf_conversions,
        strict=True,
    ):
        current_rev = current_rev * (1.0 + g_rev)
        ebit = current_rev * op_m
        fcf = ebit * fcf_c
        projected_revenues.append(current_rev)
        projected_ebits.append(ebit)
        projected_fcfs.append(fcf)

    return _discount_fcf_series(
        projected_revenues=projected_revenues,
        projected_ebits=projected_ebits,
        projected_fcfs=projected_fcfs,
        wacc=assumptions.wacc,
        terminal_growth=assumptions.terminal_growth,
        net_debt=net_debt,
        anchor_market_cap=anchor_market_cap,
        diluted_shares=diluted_shares,
    )


def run_dcf_from_input(
    model_input: FinancialModelInput | AnonymizedModelInput,
    assumptions: DCFAssumptions,
) -> DCFResult:
    """Run direct FCF-growth DCF on either Raw or Anonymized model input."""
    latest = model_input.latest
    return run_dcf(
        base_fcf=latest.free_cash_flow,
        net_debt=latest.net_debt,
        anchor_market_cap=model_input.market_anchor.market_cap,
        assumptions=assumptions,
        diluted_shares=getattr(latest, "diluted_shares", None),
    )


def run_driver_dcf_from_input(
    model_input: FinancialModelInput | AnonymizedModelInput,
    assumptions: DriverDCFAssumptions,
) -> DCFResult:
    """Run three-driver closed-form DCF on either Raw or Anonymized model input."""
    latest = model_input.latest
    return run_driver_dcf(
        base_revenue=latest.revenue,
        net_debt=latest.net_debt,
        anchor_market_cap=model_input.market_anchor.market_cap,
        assumptions=assumptions,
        diluted_shares=getattr(latest, "diluted_shares", None),
    )
