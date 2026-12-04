"""Pure-function scale-invariant financial ratios computation with EBIT <= 0 guardrails."""

from __future__ import annotations

from valuation_lab.schemas.anonymization import AnonymizedModelInput
from valuation_lab.schemas.financials import FinancialModelInput
from valuation_lab.schemas.valuation import FCFConversionFlag, FinancialRatios


def compute_financial_ratios(
    model_input: FinancialModelInput | AnonymizedModelInput,
) -> FinancialRatios:
    """Compute canonical scale-invariant financial ratios from history and market anchor.

    FCF conversion is defined on an operating-income (EBIT) basis: FCF / EBIT.
    When EBIT <= 0, fcf_conversion is set to None and fcf_conversion_flag is marked
    'non_positive_ebit' to guarantee numerical stability across loss-making firms.
    """
    history = model_input.history
    if len(history) < 2:
        raise ValueError("At least 2 fiscal years of history are required to compute ratios.")

    prev = history[-2]
    latest = history[-1]
    anchor = model_input.market_anchor

    revenue_growth_yoy = (latest.revenue - prev.revenue) / prev.revenue
    operating_margin = latest.operating_income / latest.revenue
    net_margin = latest.net_income / latest.revenue
    fcf_margin = latest.free_cash_flow / latest.revenue

    fcf_conversion: float | None
    fcf_conversion_flag: FCFConversionFlag
    if latest.operating_income <= 0:
        fcf_conversion = None
        fcf_conversion_flag = "non_positive_ebit"
    else:
        fcf_conversion = latest.free_cash_flow / latest.operating_income
        fcf_conversion_flag = "valid"

    net_debt_to_fcf: float | None = None
    ev_to_fcf: float | None = None
    if latest.free_cash_flow > 0:
        net_debt_to_fcf = latest.net_debt / latest.free_cash_flow
        ev_to_fcf = anchor.enterprise_value / latest.free_cash_flow

    ev_to_revenue = anchor.enterprise_value / latest.revenue

    pe_ratio: float | None = None
    if latest.net_income > 0:
        pe_ratio = anchor.market_cap / latest.net_income

    return FinancialRatios(
        revenue_growth_yoy=revenue_growth_yoy,
        operating_margin=operating_margin,
        net_margin=net_margin,
        fcf_margin=fcf_margin,
        fcf_conversion=fcf_conversion,
        fcf_conversion_flag=fcf_conversion_flag,
        net_debt_to_fcf=net_debt_to_fcf,
        ev_to_fcf=ev_to_fcf,
        ev_to_revenue=ev_to_revenue,
        pe_ratio=pe_ratio,
    )
