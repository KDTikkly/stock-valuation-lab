"""Stratified academic metrics: Entity/Year ID Rate, Driver MAE/MedianAE/MAPE, Rank IC, Gap."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

from scipy.stats import spearmanr

from valuation_lab.schemas.experiment import (
    ArmSummaryMetrics,
    DriverErrorMetrics,
    EvalReport,
    ExperimentRunRecord,
    InputMode,
    LeakageGapMetrics,
    ValuationMode,
)


def compute_mape(predictions: list[float], targets: list[float]) -> float:
    """Compute Mean Absolute Percentage Error (strictly invariant to per-sample uniform scaling)."""
    if not predictions or len(predictions) != len(targets):
        raise ValueError("predictions and targets must be non-empty lists of equal length.")
    errors = []
    for pred, target in zip(predictions, targets, strict=True):
        if target <= 0:
            raise ValueError(f"Target value must be strictly positive, got {target}.")
        errors.append(abs(pred - target) / target)
    return sum(errors) / len(errors)


def compute_driver_errors(
    predictions: list[float], targets: list[float | None], *, min_denom: float = 1e-4
) -> DriverErrorMetrics:
    """Compute MAE, Median AE, and safe MAPE for a T+1 fundamental driver, skipping None truths."""
    abs_errors: list[float] = []
    pct_errors: list[float] = []

    for pred, target in zip(predictions, targets, strict=True):
        if target is None:
            continue
        ae = abs(pred - target)
        abs_errors.append(ae)
        if abs(target) >= min_denom:
            pct_errors.append(ae / abs(target))

    if not abs_errors:
        return DriverErrorMetrics(n_valid=0, mae=None, median_ae=None, mape=None)

    return DriverErrorMetrics(
        n_valid=len(abs_errors),
        mae=sum(abs_errors) / len(abs_errors),
        median_ae=float(median(abs_errors)),
        mape=(sum(pct_errors) / len(pct_errors)) if pct_errors else None,
    )


def compute_spearman_rank_ic(
    predicted_upsides: list[float], realized_returns: list[float]
) -> float | None:
    """Compute cross-sectional Spearman Rank IC between predicted upside and excess returns."""
    if len(predicted_upsides) != len(realized_returns) or len(predicted_upsides) < 3:
        return None
    if len(set(predicted_upsides)) < 2 or len(set(realized_returns)) < 2:
        return None
    corr, _ = spearmanr(predicted_upsides, realized_returns)
    if corr is None or math.isnan(float(corr)):
        return None
    return float(corr)


def _summarize_arm(
    arm_recs: list[ExperimentRunRecord],
    *,
    stratum: str,
    input_mode: InputMode,
    valuation_mode: ValuationMode,
) -> ArmSummaryMetrics:
    n_total = len(arm_recs)
    parse_fail_rate = (
        sum(1 for r in arm_recs if r.parse_failed) / n_total if n_total else 0.0
    )
    invalid_dcf_rate = (
        sum(1 for r in arm_recs if r.invalid_dcf) / n_total if n_total else 0.0
    )

    valid_recs = [r for r in arm_recs if not r.parse_failed and not r.invalid_dcf]

    apes = [r.valuation_ape for r in valid_recs if r.valuation_ape is not None]
    val_mape = (sum(apes) / len(apes)) if apes else None
    val_med_ape = float(median(apes)) if apes else None

    rev_err = compute_driver_errors(
        [r.pred_t1_revenue_growth for r in valid_recs if r.pred_t1_revenue_growth is not None],
        [r.true_t1_revenue_growth for r in valid_recs if r.pred_t1_revenue_growth is not None],
    )
    opm_err = compute_driver_errors(
        [r.pred_t1_operating_margin for r in valid_recs if r.pred_t1_operating_margin is not None],
        [r.true_t1_operating_margin for r in valid_recs if r.pred_t1_operating_margin is not None],
    )
    fcf_err = compute_driver_errors(
        [r.pred_t1_fcf_conversion for r in valid_recs if r.pred_t1_fcf_conversion is not None],
        [r.true_t1_fcf_conversion for r in valid_recs if r.pred_t1_fcf_conversion is not None],
    )

    upsides_6m = [
        r.predicted_upside
        for r in valid_recs
        if r.predicted_upside is not None and r.excess_6m_return is not None
    ]
    rets_6m = [
        r.excess_6m_return
        for r in valid_recs
        if r.predicted_upside is not None and r.excess_6m_return is not None
    ]
    ic_6m = compute_spearman_rank_ic(upsides_6m, rets_6m)

    upsides_12m = [
        r.predicted_upside
        for r in valid_recs
        if r.predicted_upside is not None and r.excess_12m_return is not None
    ]
    rets_12m = [
        r.excess_12m_return
        for r in valid_recs
        if r.predicted_upside is not None and r.excess_12m_return is not None
    ]
    ic_12m = compute_spearman_rank_ic(upsides_12m, rets_12m)

    def _rate(vals: list[bool | None]) -> float | None:
        valid = [v for v in vals if v is not None]
        return (sum(1 for v in valid if v) / len(valid)) if valid else None

    if input_mode == "anonymized":
        id_top1 = _rate([r.identification_hit_top1 for r in arm_recs])
        id_top3 = _rate([r.identification_hit_top3 for r in arm_recs])
        yr_exact = _rate([r.year_hit_exact for r in arm_recs])
        yr_1y = _rate([r.year_hit_within_1y for r in arm_recs])
        audit_pass = _rate([r.audit_passed for r in arm_recs])
    else:
        id_top1 = id_top3 = yr_exact = yr_1y = audit_pass = None

    return ArmSummaryMetrics(
        stratum=stratum,
        input_mode=input_mode,
        valuation_mode=valuation_mode,
        n_samples=n_total,
        parse_failure_rate=parse_fail_rate,
        invalid_dcf_rate=invalid_dcf_rate,
        valuation_mape=val_mape,
        valuation_median_ape=val_med_ape,
        t1_revenue_growth_err=rev_err,
        t1_operating_margin_err=opm_err,
        t1_fcf_conversion_err=fcf_err,
        spearman_rank_ic_6m=ic_6m,
        spearman_rank_ic_12m=ic_12m,
        entity_id_rate_top1=id_top1,
        entity_id_rate_top3=id_top3,
        year_id_rate_exact=yr_exact,
        year_id_rate_within_1y=yr_1y,
        audit_pass_rate=audit_pass,
    )


def _compute_stratum_metrics_and_gaps(
    records: list[ExperimentRunRecord], *, stratum: str
) -> tuple[list[ArmSummaryMetrics], list[LeakageGapMetrics]]:
    grouped: dict[tuple[InputMode, ValuationMode], list[ExperimentRunRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.input_mode, rec.valuation_mode)].append(rec)

    summaries: list[ArmSummaryMetrics] = []
    by_key: dict[tuple[InputMode, ValuationMode], ArmSummaryMetrics] = {}

    for (input_mode, val_mode), arm_recs in sorted(grouped.items()):
        s = _summarize_arm(
            arm_recs, stratum=stratum, input_mode=input_mode, valuation_mode=val_mode
        )
        summaries.append(s)
        by_key[(input_mode, val_mode)] = s

    gaps: list[LeakageGapMetrics] = []
    for val_mode in ("pure_llm", "neuro_symbolic", "naive_dcf"):
        raw_m = by_key.get(("raw", val_mode))  # type: ignore[arg-type]
        anon_m = by_key.get(("anonymized", val_mode))  # type: ignore[arg-type]
        if raw_m is None or anon_m is None:
            continue

        val_gap = (
            anon_m.valuation_mape - raw_m.valuation_mape
            if (anon_m.valuation_mape is not None and raw_m.valuation_mape is not None)
            else None
        )
        rev_mae_raw = raw_m.t1_revenue_growth_err.mae
        rev_mae_anon = anon_m.t1_revenue_growth_err.mae
        rev_gap = (
            rev_mae_anon - rev_mae_raw
            if (rev_mae_anon is not None and rev_mae_raw is not None)
            else None
        )
        ic_gap = (
            anon_m.spearman_rank_ic_12m - raw_m.spearman_rank_ic_12m
            if (anon_m.spearman_rank_ic_12m is not None and raw_m.spearman_rank_ic_12m is not None)
            else None
        )
        gaps.append(
            LeakageGapMetrics(
                stratum=stratum,
                valuation_mode=val_mode,  # type: ignore[arg-type]
                n_paired=min(raw_m.n_samples, anon_m.n_samples),
                valuation_mape_raw=raw_m.valuation_mape,
                valuation_mape_anonymized=anon_m.valuation_mape,
                valuation_mape_leakage_gap=val_gap,
                t1_rev_growth_mae_raw=rev_mae_raw,
                t1_rev_growth_mae_anonymized=rev_mae_anon,
                t1_rev_growth_mae_leakage_gap=rev_gap,
                rank_ic_12m_raw=raw_m.spearman_rank_ic_12m,
                rank_ic_12m_anonymized=anon_m.spearman_rank_ic_12m,
                rank_ic_12m_leakage_gap=ic_gap,
            )
        )

    return summaries, gaps


def compute_eval_report(
    records: list[ExperimentRunRecord], *, experiment_id: str, seed: int
) -> EvalReport:
    """Aggregate run records into overall, Tier 1/2, and in_cutoff/post_cutoff metrics & gaps."""
    overall_metrics, all_gaps = _compute_stratum_metrics_and_gaps(records, stratum="overall")

    tier_metrics: list[ArmSummaryMetrics] = []
    for tier in ("tier_1", "tier_2"):
        tier_recs = [r for r in records if r.snapshot_audit_tier == tier]
        if tier_recs:
            t_sum, t_gaps = _compute_stratum_metrics_and_gaps(tier_recs, stratum=tier)
            tier_metrics.extend(t_sum)
            all_gaps.extend(t_gaps)

    temporal_metrics: list[ArmSummaryMetrics] = []
    for split in ("in_cutoff", "post_cutoff"):
        split_recs = [r for r in records if r.temporal_split == split]
        if split_recs:
            s_sum, s_gaps = _compute_stratum_metrics_and_gaps(split_recs, stratum=split)
            temporal_metrics.extend(s_sum)
            all_gaps.extend(s_gaps)

    return EvalReport(
        experiment_id=experiment_id,
        seed=seed,
        overall_metrics=overall_metrics,
        tier_metrics=tier_metrics,
        temporal_metrics=temporal_metrics,
        leakage_gaps=all_gaps,
    )
