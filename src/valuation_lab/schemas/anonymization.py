"""Schemas for Scale-Invariant Perturbation & Dual-Probe Tier 1 / Tier 2 Anonymization Audit."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

AuditTier = Literal["tier_1", "tier_2"]
LeakageSource = Literal["none", "profile_fingerprint", "residual_text"]


class AnonymizedFiscalYearRecord(BaseModel):
    """Scaled financial statement record without diluted_shares or calendar dates."""

    period_label: str = Field(..., pattern=r"^T(-\d+)?$")
    revenue: float = Field(..., gt=0)
    operating_income: float
    net_income: float
    operating_cash_flow: float
    capex: float = Field(..., ge=0)
    cash_and_equivalents: float = Field(..., ge=0)
    short_term_investments: float = Field(default=0.0, ge=0)
    total_debt: float = Field(..., ge=0)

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


class AnonymizedMarketAnchor(BaseModel):
    """Scaled point-in-time Total Market Cap & EV anchor (no share_price or calendar date)."""

    period_label: str = Field(default="T")
    market_cap: float = Field(..., gt=0)
    enterprise_value: float = Field(..., gt=0)


class MacroRateBucket(BaseModel):
    """50bps-bucketed macro 10Y risk-free rate preserving WACC anchor without leaking date."""

    bucket_label: str = Field(..., description="e.g. '4.00% - 4.50%'")
    regime_label: str = Field(..., description="e.g. 'Elevated Rate Environment'")
    midpoint_rate: float = Field(..., ge=0.0, le=0.25)


class AnonymizedFilingText(BaseModel):
    """Entity-neutered concise 10-K excerpts."""

    business_summary: str
    mda_summary: str


class AnonymizedModelInput(BaseModel):
    """Anonymized & scaled input passed to valuation LLMs (no shares, share_price, or identity)."""

    anonymous_id: str = Field(..., min_length=1)
    sector: str = Field(..., min_length=1)
    currency_unit: str = Field(default="Scaled Currency Units (SCU)")
    history: list[AnonymizedFiscalYearRecord] = Field(..., min_length=2)
    market_anchor: AnonymizedMarketAnchor
    macro_rate_bucket: MacroRateBucket
    filing_text: AnonymizedFilingText

    @property
    def latest(self) -> AnonymizedFiscalYearRecord:
        return self.history[-1]


class JudgePrediction(BaseModel):
    """Structured response from the adversarial Identification Judge LLM (entity + year)."""

    top3_tickers: list[str] = Field(default_factory=list, max_length=3)
    top3_names: list[str] = Field(default_factory=list, max_length=3)
    guessed_fiscal_year: int | None = Field(default=None, ge=1990, le=2100)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    leaked_clues: list[str] = Field(default_factory=list)


class AuditRoundRecord(BaseModel):
    """Single Probe 1 (Text-Only) iteration of adversarial audit and rewriting."""

    round_index: int = Field(..., ge=1)
    judge_prediction: JudgePrediction
    hit_top1: bool
    hit_top3: bool
    year_hit_exact: bool = False
    rewritten: bool


class FullModalAuditRecord(BaseModel):
    """Probe 2 (Full-Modal: neutered text + scaled financials + ratios + rate bucket) audit."""

    judge_prediction: JudgePrediction
    hit_top1: bool
    hit_top3: bool
    year_hit_exact: bool
    year_hit_within_1y: bool


class NeuteringReport(BaseModel):
    """Dual-probe audit report assigning Tier 1 (clean) vs. Tier 2 (fingerprint/residual)."""

    max_rounds: int = Field(..., ge=1)
    rounds_executed: int = Field(..., ge=1)
    text_probe_passed: bool
    audit_passed: bool
    audit_tier: AuditTier
    leakage_source: LeakageSource
    final_hit_top1: bool
    final_hit_top3: bool
    final_year_hit_exact: bool
    final_year_hit_within_1y: bool
    rounds: list[AuditRoundRecord] = Field(default_factory=list)
    full_modal_audit: FullModalAuditRecord


class AnonymizedSnapshot(BaseModel):
    """Full anonymized benchmark snapshot (metadata kept separate from model_input)."""

    snapshot_id: str
    seed: int
    scale_factor: float = Field(..., gt=0)
    model_input: AnonymizedModelInput
    neutering_report: NeuteringReport
