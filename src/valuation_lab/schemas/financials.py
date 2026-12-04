"""Point-in-time financial snapshot schemas with strict anti-lookahead & dual ground truth."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator

TemporalSplit = Literal["in_cutoff", "post_cutoff"]

# v0.1 concise 10-K excerpt budget (~1,500-3,000 tokens -> ~14,000 chars hard guardrail)
MAX_EXCERPT_CHARS = 14_000


class CompanyIdentity(BaseModel):
    """Identifying metadata for a public company (never exposed in anonymized prompts)."""

    ticker: str = Field(..., min_length=1, max_length=12)
    cik: str = Field(..., pattern=r"^\d{10}$")
    name: str = Field(..., min_length=1)
    sector: str = Field(..., min_length=1)
    sector_etf: str = Field(default="SPY", min_length=1, max_length=12)
    brand_terms: list[str] = Field(default_factory=list)
    executive_terms: list[str] = Field(default_factory=list)
    geo_terms: list[str] = Field(default_factory=list)


class FieldProvenance(BaseModel):
    """Audit trail recording exact SEC EDGAR XBRL tag and filing date for a field."""

    field_name: str
    xbrl_tag: str
    fiscal_year: int
    period_end: date
    filed_date: date
    unit: str


class FiscalYearRecord(BaseModel):
    """Canonical annual financial statement figures for a single fiscal year (in USD)."""

    fiscal_year: int = Field(..., ge=1990, le=2100)
    period_end: date
    revenue: float = Field(..., gt=0)
    operating_income: float
    net_income: float
    operating_cash_flow: float
    capex: float = Field(..., ge=0, description="Positive magnitude of capital expenditures")
    cash_and_equivalents: float = Field(..., ge=0)
    short_term_investments: float = Field(default=0.0, ge=0)
    total_debt: float = Field(..., ge=0)
    diluted_shares: float = Field(..., gt=0)

    @computed_field
    @property
    def free_cash_flow(self) -> float:
        return self.operating_cash_flow - self.capex

    @computed_field
    @property
    def total_cash(self) -> float:
        return self.cash_and_equivalents + self.short_term_investments

    @computed_field
    @property
    def net_debt(self) -> float:
        return self.total_debt - self.total_cash


class MarketAnchor(BaseModel):
    """Point-in-time market pricing strictly on or before the 10-K filing_date."""

    price_date: date
    share_price: float = Field(..., gt=0)
    market_cap: float = Field(..., gt=0)
    enterprise_value: float = Field(..., gt=0)


class MacroRateContext(BaseModel):
    """Point-in-time macro risk-free rate environment strictly on or before filing_date."""

    rate_date: date
    risk_free_rate_10y: float = Field(
        ..., ge=0.0, le=0.25, description="10-Year US Treasury yield as decimal (e.g. 0.0425)."
    )
    source: str = Field(default="^TNX")


class FilingTextExcerpt(BaseModel):
    """Curated 10-K qualitative excerpts (Item 1 Business & Item 7 MD&A, ~1.5k-3k tokens)."""

    business_summary: str = Field(..., min_length=1)
    mda_summary: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _enforce_concise_token_budget(self) -> FilingTextExcerpt:
        total_chars = len(self.business_summary) + len(self.mda_summary)
        if total_chars > MAX_EXCERPT_CHARS:
            raise ValueError(
                f"Combined 10-K excerpt length ({total_chars} chars) exceeds v0.1 concise "
                f"budget ({MAX_EXCERPT_CHARS} chars / ~3,000 tokens)."
            )
        return self

    @computed_field
    @property
    def approx_tokens(self) -> int:
        return max(1, (len(self.business_summary) + len(self.mda_summary)) // 4)


class FinancialModelInput(BaseModel):
    """Strictly Point-in-Time inputs visible to valuation models (no future leakage)."""

    currency: str = Field(default="USD")
    history: list[FiscalYearRecord] = Field(..., min_length=2)
    market_anchor: MarketAnchor
    macro_context: MacroRateContext
    filing_text: FilingTextExcerpt
    provenance: list[FieldProvenance] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_chronological_history(self) -> FinancialModelInput:
        years = [rec.fiscal_year for rec in self.history]
        if years != sorted(years) or len(set(years)) != len(years):
            raise ValueError("Financial history must be strictly ascending by fiscal_year.")
        return self

    @property
    def latest(self) -> FiscalYearRecord:
        return self.history[-1]


class FundamentalGroundTruth(BaseModel):
    """Realized T+1 fundamental drivers from the subsequent 10-K (all Optional for post_cutoff)."""

    t1_fiscal_year: int | None = None
    t1_filing_date: date | None = None
    t1_revenue_growth: float | None = Field(
        default=None, description="(Revenue_{T+1} / Revenue_T) - 1"
    )
    t1_operating_margin: float | None = Field(
        default=None, description="EBIT_{T+1} / Revenue_{T+1}"
    )
    t1_fcf_conversion: float | None = Field(
        default=None, description="FCF_{T+1} / EBIT_{T+1}; None if EBIT_{T+1} <= 0 or unavailable"
    )


class MarketGroundTruth(BaseModel):
    """Post-filing market consensus & sector-neutral excess returns (Optional for post_cutoff)."""

    consensus_date: date | None = None
    consensus_market_cap: float | None = Field(default=None, gt=0)
    consensus_enterprise_value: float | None = Field(default=None, gt=0)
    sector_etf: str = Field(default="SPY")
    forward_6m_return: float | None = None
    sector_etf_6m_return: float | None = None
    excess_6m_return: float | None = Field(
        default=None, description="forward_6m_return - sector_etf_6m_return"
    )
    forward_12m_return: float | None = None
    sector_etf_12m_return: float | None = None
    excess_12m_return: float | None = Field(
        default=None, description="forward_12m_return - sector_etf_12m_return"
    )


class ValuationGroundTruth(BaseModel):
    """Dual-anchored post-filing evaluation targets (strictly isolated from model inputs)."""

    fundamental_truth: FundamentalGroundTruth = Field(default_factory=FundamentalGroundTruth)
    market_truth: MarketGroundTruth = Field(default_factory=MarketGroundTruth)


class PointInTimeSnapshot(BaseModel):
    """Complete Point-in-Time benchmark instance for one company-year."""

    snapshot_id: str = Field(..., min_length=1)
    company: CompanyIdentity
    fiscal_year: int
    filing_date: date
    temporal_split: TemporalSplit = Field(default="in_cutoff")
    model_input: FinancialModelInput
    ground_truth: ValuationGroundTruth

    @model_validator(mode="after")
    def _enforce_no_lookahead(self) -> PointInTimeSnapshot:
        if self.model_input.market_anchor.price_date > self.filing_date:
            raise ValueError(
                f"Lookahead violation: market_anchor.price_date "
                f"({self.model_input.market_anchor.price_date}) > filing_date ({self.filing_date})."
            )
        if self.model_input.macro_context.rate_date > self.filing_date:
            raise ValueError(
                f"Lookahead violation: macro_context.rate_date "
                f"({self.model_input.macro_context.rate_date}) > filing_date ({self.filing_date})."
            )
        for prov in self.model_input.provenance:
            if prov.filed_date > self.filing_date:
                raise ValueError(
                    f"Lookahead violation: XBRL fact '{prov.xbrl_tag}' filed on "
                    f"{prov.filed_date} > filing_date ({self.filing_date})."
                )
        cons_dt = self.ground_truth.market_truth.consensus_date
        if cons_dt is not None and cons_dt <= self.filing_date:
            raise ValueError(
                f"GroundTruth consensus_date ({cons_dt}) must be strictly after "
                f"filing_date ({self.filing_date})."
            )
        t1_dt = self.ground_truth.fundamental_truth.t1_filing_date
        if t1_dt is not None and t1_dt <= self.filing_date:
            raise ValueError(
                f"GroundTruth t1_filing_date ({t1_dt}) must be strictly after "
                f"filing_date ({self.filing_date})."
            )
        return self
