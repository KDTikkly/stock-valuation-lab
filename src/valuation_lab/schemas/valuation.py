"""Valuation model assumption, fundamental driver forecast, and output schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

FCFConversionFlag = Literal["valid", "non_positive_ebit"]


class FinancialRatios(BaseModel):
    """Scale-invariant financial ratios derived from historical statements."""

    revenue_growth_yoy: float
    operating_margin: float
    net_margin: float
    fcf_margin: float
    fcf_conversion: float | None = Field(
        default=None,
        description="FCF / EBIT (Operating Income); None when EBIT <= 0.",
    )
    fcf_conversion_flag: FCFConversionFlag = Field(
        default="valid",
        description="Explicit robustness flag when EBIT <= 0 makes FCF/EBIT ill-defined.",
    )
    net_debt_to_fcf: float | None = None
    ev_to_fcf: float | None = None
    ev_to_revenue: float
    pe_ratio: float | None = None


class FundamentalDriverForecast(BaseModel):
    """Structured T+1 fundamental driver predictions (shared by Pure LLM & Neuro-Symbolic)."""

    t1_revenue_growth: float = Field(..., ge=-0.8, le=5.0)
    t1_operating_margin: float = Field(..., ge=-1.0, le=0.95)
    t1_fcf_conversion: float = Field(..., ge=-2.0, le=3.0)


class DCFAssumptions(BaseModel):
    """Direct FCF-growth assumptions for deterministic FCFF DCF."""

    fcf_growth_rates: list[float] = Field(
        ...,
        min_length=1,
        max_length=15,
        description="Annual FCF growth rates for each explicit forecast year.",
    )
    wacc: float = Field(..., gt=0.0, lt=0.5, description="Weighted average cost of capital.")
    terminal_growth: float = Field(
        ..., gt=-0.05, lt=0.15, description="Perpetual Gordon Growth rate."
    )
    rationale: str = Field(default="", description="Qualitative justification for assumptions.")

    @model_validator(mode="after")
    def _check_wacc_gt_terminal_growth(self) -> DCFAssumptions:
        if self.terminal_growth >= self.wacc:
            raise ValueError(
                f"terminal_growth ({self.terminal_growth:.4f}) must be strictly less than "
                f"wacc ({self.wacc:.4f})."
            )
        return self


class DriverDCFAssumptions(BaseModel):
    """Three-driver closed-form DCF assumptions: Revenue -> EBIT -> FCF."""

    revenue_growth_rates: list[float] = Field(..., min_length=1, max_length=15)
    operating_margins: list[float] = Field(..., min_length=1, max_length=15)
    fcf_conversions: list[float] = Field(..., min_length=1, max_length=15)
    wacc: float = Field(..., gt=0.0, lt=0.5)
    terminal_growth: float = Field(..., gt=-0.05, lt=0.15)
    rationale: str = Field(default="")

    @model_validator(mode="after")
    def _validate_driver_lengths_and_discount(self) -> DriverDCFAssumptions:
        n = len(self.revenue_growth_rates)
        if len(self.operating_margins) != n or len(self.fcf_conversions) != n:
            raise ValueError(
                "revenue_growth_rates, operating_margins, and fcf_conversions "
                "must have equal length."
            )
        if self.terminal_growth >= self.wacc:
            raise ValueError(
                f"terminal_growth ({self.terminal_growth:.4f}) must be strictly less than "
                f"wacc ({self.wacc:.4f})."
            )
        return self

    @property
    def t1_drivers(self) -> FundamentalDriverForecast:
        return FundamentalDriverForecast(
            t1_revenue_growth=self.revenue_growth_rates[0],
            t1_operating_margin=self.operating_margins[0],
            t1_fcf_conversion=self.fcf_conversions[0],
        )


class DCFResult(BaseModel):
    """Deterministic DCF valuation output at Total Equity Value / Market Cap level."""

    projected_revenues: list[float] | None = None
    projected_ebits: list[float] | None = None
    projected_fcfs: list[float]
    discounted_fcfs: list[float]
    pv_explicit_fcf: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    implied_share_price: float | None = Field(
        default=None,
        description=(
            "Optional per-share value; None in anonymized mode where share count is hidden."
        ),
    )
    implied_upside: float = Field(
        ..., description="(equity_value / anchor_market_cap) - 1; strictly scale-invariant."
    )


class ReverseDCFResult(BaseModel):
    """Market-implied constant explicit-period FCF growth rate from Reverse DCF."""

    implied_fcf_growth: float
    target_equity_value: float
    reconstructed_equity_value: float
    pricing_error: float
    wacc: float
    terminal_growth: float
    forecast_years: int
