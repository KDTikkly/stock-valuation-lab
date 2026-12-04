"""Pure Python Reverse DCF solver recovering market-implied FCF growth rate."""

from __future__ import annotations

from scipy.optimize import brentq

from valuation_lab.schemas.anonymization import AnonymizedModelInput
from valuation_lab.schemas.financials import FinancialModelInput
from valuation_lab.schemas.valuation import DCFAssumptions, ReverseDCFResult
from valuation_lab.valuation.dcf import run_dcf


def solve_reverse_dcf(
    *,
    base_fcf: float,
    net_debt: float,
    target_equity_value: float,
    wacc: float,
    terminal_growth: float,
    forecast_years: int = 5,
    diluted_shares: float | None = None,
    growth_lower_bound: float = -0.50,
    growth_upper_bound: float = 1.50,
) -> ReverseDCFResult:
    """Solve for the constant explicit-period FCF growth rate implied by target_equity_value."""
    if base_fcf <= 0:
        raise ValueError(f"base_fcf must be strictly positive, got {base_fcf}.")
    if target_equity_value <= 0:
        raise ValueError(
            f"target_equity_value must be strictly positive, got {target_equity_value}."
        )
    if terminal_growth >= wacc:
        raise ValueError(f"terminal_growth ({terminal_growth}) must be < wacc ({wacc}).")
    if forecast_years < 1:
        raise ValueError(f"forecast_years must be >= 1, got {forecast_years}.")

    def _objective(growth: float) -> float:
        assumptions = DCFAssumptions(
            fcf_growth_rates=[growth] * forecast_years,
            wacc=wacc,
            terminal_growth=terminal_growth,
        )
        res = run_dcf(
            base_fcf=base_fcf,
            net_debt=net_debt,
            anchor_market_cap=target_equity_value,
            assumptions=assumptions,
            diluted_shares=diluted_shares,
        )
        return (res.equity_value - target_equity_value) / target_equity_value

    f_low = _objective(growth_lower_bound)
    f_high = _objective(growth_upper_bound)
    if f_low * f_high > 0:
        raise ValueError(
            f"Target equity value {target_equity_value:.2f} is outside solvable growth bracket "
            f"[{growth_lower_bound:.2%}, {growth_upper_bound:.2%}] "
            f"(residuals: {f_low:.4f}, {f_high:.4f})."
        )

    implied_growth = float(
        brentq(_objective, growth_lower_bound, growth_upper_bound, xtol=1e-12, rtol=1e-12)
    )
    reconstructed = run_dcf(
        base_fcf=base_fcf,
        net_debt=net_debt,
        anchor_market_cap=target_equity_value,
        assumptions=DCFAssumptions(
            fcf_growth_rates=[implied_growth] * forecast_years,
            wacc=wacc,
            terminal_growth=terminal_growth,
        ),
        diluted_shares=diluted_shares,
    )
    return ReverseDCFResult(
        implied_fcf_growth=implied_growth,
        target_equity_value=target_equity_value,
        reconstructed_equity_value=reconstructed.equity_value,
        pricing_error=abs(reconstructed.equity_value - target_equity_value) / target_equity_value,
        wacc=wacc,
        terminal_growth=terminal_growth,
        forecast_years=forecast_years,
    )


def solve_reverse_dcf_from_input(
    model_input: FinancialModelInput | AnonymizedModelInput,
    *,
    wacc: float,
    terminal_growth: float,
    forecast_years: int = 5,
) -> ReverseDCFResult:
    """Solve Reverse DCF against the point-in-time Total Market Cap anchor."""
    latest = model_input.latest
    return solve_reverse_dcf(
        base_fcf=latest.free_cash_flow,
        net_debt=latest.net_debt,
        target_equity_value=model_input.market_anchor.market_cap,
        wacc=wacc,
        terminal_growth=terminal_growth,
        forecast_years=forecast_years,
        diluted_shares=getattr(latest, "diluted_shares", None),
    )
