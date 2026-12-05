"""Experiment configuration, run log, and stratified evaluation metric schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from valuation_lab.schemas.anonymization import AuditTier, LeakageSource
from valuation_lab.schemas.financials import TemporalSplit
from valuation_lab.schemas.valuation import FundamentalDriverForecast

InputMode = Literal["raw", "anonymized"]
ValuationMode = Literal["pure_llm", "neuro_symbolic", "naive_dcf"]


class LLMConfig(BaseModel):
    """Provider-agnostic LLM configuration (API keys read strictly from environment)."""

    provider: Literal["mock", "openai", "deepseek", "gemini"] = "mock"
    model: str = "mock-valuation-v1"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ExperimentArmsConfig(BaseModel):
    """2x2 experimental grid definition."""

    input_modes: list[InputMode] = Field(default_factory=lambda: ["raw", "anonymized"])
    valuation_modes: list[ValuationMode] = Field(
        default_factory=lambda: ["pure_llm", "neuro_symbolic"]
    )


class DCFDefaultsConfig(BaseModel):
    """Guardrail bounds for deterministic driver-based DCF execution."""

    forecast_years: int = Field(default=5, ge=1, le=10)
    terminal_growth_floor: float = 0.01
    terminal_growth_cap: float = 0.04
    wacc_floor: float = 0.05
    wacc_cap: float = 0.16


class ExperimentConfig(BaseModel):
    """YAML-loaded configuration for a reproducible benchmark experiment.

    Supports decoupled judge_llm (Probe 1/2 anonymization & Tier 1/2 audit) and eval_llm
    (tested valuation model); both fall back to `llm` when omitted.
    """

    experiment_id: str = Field(..., min_length=1)
    description: str = ""
    seed: int = 42
    snapshot_dir: str = "data/fixtures"
    output_dir: str = "runs"
    cache_dir: str = ".cache/llm_responses"
    max_anonymization_rounds: int = Field(default=3, ge=1, le=10)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    judge_llm: LLMConfig | None = None
    eval_llm: LLMConfig | None = None
    arms: ExperimentArmsConfig = Field(default_factory=ExperimentArmsConfig)
    dcf_defaults: DCFDefaultsConfig = Field(default_factory=DCFDefaultsConfig)

    @property
    def resolved_judge_llm(self) -> LLMConfig:
        return self.judge_llm or self.llm

    @property
    def resolved_eval_llm(self) -> LLMConfig:
        return self.eval_llm or self.llm


class PureLLMValuationOutput(BaseModel):
    """Structured output required from Pure LLM arm (Total Equity Value + T+1 drivers)."""

    estimated_equity_value: float = Field(..., gt=0)
    estimated_upside: float
    t1_drivers: FundamentalDriverForecast
    rationale: str = ""


class ExperimentRunRecord(BaseModel):
    """Single company × arm execution log stored in results.jsonl."""

    experiment_id: str
    snapshot_id: str
    ticker: str
    sector: str
    temporal_split: TemporalSplit
    input_mode: InputMode
    valuation_mode: ValuationMode
    seed: int
    scale_factor: float = Field(default=1.0, gt=0)

    # Failure & reasoning audit fields (experiment continues gracefully on structured parse error)
    parse_failed: bool = False
    invalid_dcf: bool = False
    error_message: str | None = None
    reasoning_content: str | None = None

    # Model predictions (Optional when parse_failed or invalid_dcf is True)
    predicted_equity_value: float | None = Field(default=None, gt=0)
    predicted_upside: float | None = None
    pred_t1_revenue_growth: float | None = None
    pred_t1_operating_margin: float | None = None
    pred_t1_fcf_conversion: float | None = None

    # Dual-anchored Ground Truths (all Optional to support newest post_cutoff samples)
    effective_consensus_market_cap: float | None = Field(default=None, gt=0)
    valuation_ape: float | None = Field(default=None, ge=0)
    true_t1_revenue_growth: float | None = None
    true_t1_operating_margin: float | None = None
    true_t1_fcf_conversion: float | None = None
    excess_6m_return: float | None = None
    excess_12m_return: float | None = None

    # Audit stratification (snapshot_audit_tier attached to both arms for matched Tier Leakage Gap)
    snapshot_audit_tier: AuditTier | None = None
    leakage_source: LeakageSource | None = None
    identification_hit_top1: bool | None = None
    identification_hit_top3: bool | None = None
    year_hit_exact: bool | None = None
    year_hit_within_1y: bool | None = None
    audit_passed: bool | None = None

    rationale: str = ""
    prompt_preview: str = ""


class DriverErrorMetrics(BaseModel):
    """Forecast error statistics for a single T+1 fundamental driver (skips missing truths)."""

    n_valid: int = 0
    mae: float | None = None
    median_ae: float | None = None
    mape: float | None = None


class ArmSummaryMetrics(BaseModel):
    """Aggregated evaluation metrics for one cell in the 2x2 grid (overall or stratified)."""

    stratum: str = "overall"
    input_mode: InputMode
    valuation_mode: ValuationMode
    n_samples: int
    parse_failure_rate: float = 0.0
    invalid_dcf_rate: float = 0.0
    valuation_mape: float | None = None
    valuation_median_ape: float | None = None
    t1_revenue_growth_err: DriverErrorMetrics = Field(default_factory=DriverErrorMetrics)
    t1_operating_margin_err: DriverErrorMetrics = Field(default_factory=DriverErrorMetrics)
    t1_fcf_conversion_err: DriverErrorMetrics = Field(default_factory=DriverErrorMetrics)
    spearman_rank_ic_6m: float | None = None
    spearman_rank_ic_12m: float | None = None
    entity_id_rate_top1: float | None = None
    entity_id_rate_top3: float | None = None
    year_id_rate_exact: float | None = None
    year_id_rate_within_1y: float | None = None
    audit_pass_rate: float | None = None


class LeakageGapMetrics(BaseModel):
    """Performance degradation from Raw to Anonymized for a given stratum & valuation mode."""

    stratum: str = "overall"
    valuation_mode: ValuationMode
    n_paired: int = 0
    valuation_mape_raw: float | None = None
    valuation_mape_anonymized: float | None = None
    valuation_mape_leakage_gap: float | None = Field(
        default=None,
        description="mape_anonymized - mape_raw (positive = degradation under anonymization)",
    )
    t1_rev_growth_mae_raw: float | None = None
    t1_rev_growth_mae_anonymized: float | None = None
    t1_rev_growth_mae_leakage_gap: float | None = None
    rank_ic_12m_raw: float | None = None
    rank_ic_12m_anonymized: float | None = None
    rank_ic_12m_leakage_gap: float | None = Field(
        default=None,
        description="rank_ic_12m_anonymized - rank_ic_12m_raw (negative = degradation)",
    )


class EvalReport(BaseModel):
    """Complete overall + Tier 1/2 + in_cutoff/post_cutoff evaluation report."""

    experiment_id: str
    seed: int
    overall_metrics: list[ArmSummaryMetrics]
    tier_metrics: list[ArmSummaryMetrics] = Field(default_factory=list)
    temporal_metrics: list[ArmSummaryMetrics] = Field(default_factory=list)
    leakage_gaps: list[LeakageGapMetrics] = Field(default_factory=list)
