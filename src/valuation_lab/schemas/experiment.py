"""Experiment configuration, run log, and evaluation metric schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

InputMode = Literal["raw", "anonymized"]
ValuationMode = Literal["pure_llm", "neuro_symbolic"]


class LLMConfig(BaseModel):
    """Provider-agnostic LLM configuration."""

    provider: Literal["mock", "openai", "gemini"] = "mock"
    model: str = "mock-valuation-v1"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ExperimentArmsConfig(BaseModel):
    """2x2 experimental grid definition."""

    input_modes: list[InputMode] = Field(default_factory=lambda: ["raw", "anonymized"])
    valuation_modes: list[ValuationMode] = Field(
        default_factory=lambda: ["pure_llm", "neuro_symbolic"]
    )


class DCFDefaultsConfig(BaseModel):
    """Guardrail bounds for deterministic DCF execution."""

    forecast_years: int = Field(default=5, ge=1, le=10)
    terminal_growth_floor: float = 0.01
    terminal_growth_cap: float = 0.04
    wacc_floor: float = 0.05
    wacc_cap: float = 0.16


class ExperimentConfig(BaseModel):
    """YAML-loaded configuration for a reproducible benchmark experiment."""

    experiment_id: str = Field(..., min_length=1)
    description: str = ""
    seed: int = 42
    snapshot_dir: str = "data/fixtures"
    output_dir: str = "runs"
    max_anonymization_rounds: int = Field(default=3, ge=1, le=10)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    arms: ExperimentArmsConfig = Field(default_factory=ExperimentArmsConfig)
    dcf_defaults: DCFDefaultsConfig = Field(default_factory=DCFDefaultsConfig)


class PureLLMValuationOutput(BaseModel):
    """Structured output required from the Pure LLM end-to-end valuation arm."""

    estimated_equity_value: float = Field(..., gt=0)
    estimated_upside: float
    rationale: str = ""


class ExperimentRunRecord(BaseModel):
    """Single company × arm execution log stored in results.jsonl."""

    experiment_id: str
    snapshot_id: str
    ticker: str
    input_mode: InputMode
    valuation_mode: ValuationMode
    seed: int
    scale_factor: float = Field(default=1.0, gt=0)
    predicted_equity_value: float = Field(..., gt=0)
    predicted_upside: float
    effective_consensus_market_cap: float = Field(..., gt=0)
    absolute_percentage_error: float = Field(..., ge=0)
    forward_6m_return: float | None = None
    forward_12m_return: float | None = None
    identification_hit_top1: bool | None = None
    identification_hit_top3: bool | None = None
    audit_passed: bool | None = None
    rationale: str = ""
    prompt_preview: str = ""


class ArmSummaryMetrics(BaseModel):
    """Aggregated evaluation metrics for one cell in the 2x2 grid."""

    input_mode: InputMode
    valuation_mode: ValuationMode
    n_samples: int
    mape: float
    spearman_rank_ic_6m: float | None = None
    spearman_rank_ic_12m: float | None = None
    identification_rate_top1: float | None = None
    identification_rate_top3: float | None = None
    audit_pass_rate: float | None = None


class LeakageGapMetrics(BaseModel):
    """Performance degradation from Raw to Anonymized for a given valuation mode."""

    valuation_mode: ValuationMode
    mape_raw: float
    mape_anonymized: float
    mape_leakage_gap: float = Field(
        ..., description="mape_anonymized - mape_raw (positive = degradation under anonymization)"
    )
    rank_ic_12m_raw: float | None = None
    rank_ic_12m_anonymized: float | None = None
    rank_ic_12m_leakage_gap: float | None = Field(
        default=None,
        description="rank_ic_12m_anonymized - rank_ic_12m_raw (negative = degradation)",
    )


class EvalReport(BaseModel):
    """Complete evaluation report for an experiment."""

    experiment_id: str
    seed: int
    arm_metrics: list[ArmSummaryMetrics]
    leakage_gaps: list[LeakageGapMetrics]
