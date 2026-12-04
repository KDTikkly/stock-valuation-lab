"""Milestone 3 unit tests for Driver MAE/Median AE/MAPE, Rank IC, ID Rate, and Tier Leakage Gap."""

from __future__ import annotations

from valuation_lab.eval.metrics import (
    compute_driver_errors,
    compute_eval_report,
    compute_mape,
    compute_spearman_rank_ic,
)
from valuation_lab.schemas.experiment import ExperimentRunRecord


def test_mape_exact_and_scale_invariant() -> None:
    """MAPE must match analytical value and remain invariant under per-sample scaling k_i."""
    preds = [110.0, 180.0, 250.0]
    targets = [100.0, 200.0, 250.0]
    expected = (0.10 + 0.10 + 0.0) / 3.0
    assert abs(compute_mape(preds, targets) - expected) < 1e-12

    ks = [0.27, 4.13, 19.5]
    scaled_preds = [p * k for p, k in zip(preds, ks, strict=True)]
    scaled_targets = [t * k for t, k in zip(targets, ks, strict=True)]
    assert abs(compute_mape(scaled_preds, scaled_targets) - expected) < 1e-12


def test_driver_errors_skips_none_and_computes_median_ae() -> None:
    """Driver errors skip None truths, guard near-zero denominators, and report Median AE."""
    # Errors: |0.12-0.10|=0.02, |0.11-0.10|=0.01, |0.50-0.00|=0.50 (near-zero denom skipped in MAPE)
    # Plus one None truth (post_cutoff) that must be skipped completely.
    err = compute_driver_errors(
        predictions=[0.12, 0.11, 0.50, 0.25],
        targets=[0.10, 0.10, 0.00, None],
    )
    assert err.n_valid == 3
    assert err.mae is not None and abs(err.mae - ((0.02 + 0.01 + 0.50) / 3.0)) < 1e-12
    # Median AE = 0.02 (robust against the 0.50 outlier!)
    assert err.median_ae is not None and abs(err.median_ae - 0.02) < 1e-12
    # Safe MAPE averages only the 2 non-zero targets: (0.20 + 0.10) / 2 = 0.15
    assert err.mape is not None and abs(err.mape - 0.15) < 1e-12

    all_none = compute_driver_errors(predictions=[0.1, 0.2], targets=[None, None])
    assert all_none.n_valid == 0
    assert all_none.mae is None
    assert all_none.median_ae is None


def test_spearman_rank_ic_perfect_and_degenerate_cases() -> None:
    """Verify Spearman Rank IC on monotone rankings and constant edge cases."""
    ic_pos = compute_spearman_rank_ic([0.05, 0.10, 0.20, 0.35], [0.01, 0.04, 0.12, 0.25])
    assert ic_pos is not None and abs(ic_pos - 1.0) < 1e-12

    ic_neg = compute_spearman_rank_ic([0.35, 0.20, 0.10, 0.05], [0.01, 0.04, 0.12, 0.25])
    assert ic_neg is not None and abs(ic_neg - (-1.0)) < 1e-12

    assert compute_spearman_rank_ic([0.1, 0.1, 0.1], [0.01, 0.02, 0.03]) is None


def _make_record(
    *,
    sid: str,
    ticker: str,
    input_mode: str,
    tier: str,
    split: str,
    ape: float,
    upside: float,
    excess_12m: float | None,
    pred_g: float,
    true_g: float | None,
    hit_top1: bool | None = None,
    hit_top3: bool | None = None,
    yr_exact: bool | None = None,
) -> ExperimentRunRecord:
    return ExperimentRunRecord(
        experiment_id="t1",
        snapshot_id=sid,
        ticker=ticker,
        sector="Information Technology",
        temporal_split=split,  # type: ignore[arg-type]
        input_mode=input_mode,  # type: ignore[arg-type]
        valuation_mode="pure_llm",
        seed=42,
        scale_factor=1.0 if input_mode == "raw" else 2.5,
        predicted_equity_value=100.0 * (1.0 + ape),
        predicted_upside=upside,
        pred_t1_revenue_growth=pred_g,
        pred_t1_operating_margin=0.25,
        pred_t1_fcf_conversion=0.80,
        effective_consensus_market_cap=100.0,
        valuation_ape=ape,
        true_t1_revenue_growth=true_g,
        true_t1_operating_margin=0.25 if true_g is not None else None,
        true_t1_fcf_conversion=0.80 if true_g is not None else None,
        excess_12m_return=excess_12m,
        snapshot_audit_tier=tier,  # type: ignore[arg-type]
        identification_hit_top1=hit_top1,
        identification_hit_top3=hit_top3,
        year_hit_exact=yr_exact,
        year_hit_within_1y=yr_exact,
        audit_passed=(not hit_top3) if hit_top3 is not None else None,
    )


def test_eval_report_computes_stratified_tier_and_temporal_leakage_gaps() -> None:
    """Verify overall, Tier 1/2, and in_cutoff/post_cutoff metrics & Leakage Gaps."""
    records = [
        # Raw records (2 Tier 1 in_cutoff, 1 Tier 2 in_cutoff, 1 Tier 2 post_cutoff with None)
        _make_record(
            sid="A_2023",
            ticker="A",
            input_mode="raw",
            tier="tier_1",
            split="in_cutoff",
            ape=0.05,
            upside=0.05,
            excess_12m=0.10,
            pred_g=0.10,
            true_g=0.10,
        ),
        _make_record(
            sid="B_2023",
            ticker="B",
            input_mode="raw",
            tier="tier_1",
            split="in_cutoff",
            ape=0.05,
            upside=0.10,
            excess_12m=0.20,
            pred_g=0.12,
            true_g=0.10,
        ),
        _make_record(
            sid="N_2024",
            ticker="NVDA",
            input_mode="raw",
            tier="tier_2",
            split="in_cutoff",
            ape=0.05,
            upside=0.30,
            excess_12m=0.50,
            pred_g=1.10,
            true_g=1.10,
        ),
        _make_record(
            sid="N_2025",
            ticker="NVDA",
            input_mode="raw",
            tier="tier_2",
            split="post_cutoff",
            ape=0.05,
            upside=0.15,
            excess_12m=None,
            pred_g=0.40,
            true_g=None,
        ),
        # Anonymized records: Tier 1 degrades (+0.15 APE), Tier 2 degrades less (+0.03 APE)
        _make_record(
            sid="A_2023",
            ticker="A",
            input_mode="anonymized",
            tier="tier_1",
            split="in_cutoff",
            ape=0.20,
            upside=0.20,
            excess_12m=0.10,
            pred_g=0.14,
            true_g=0.10,
            hit_top1=False,
            hit_top3=False,
            yr_exact=False,
        ),
        _make_record(
            sid="B_2023",
            ticker="B",
            input_mode="anonymized",
            tier="tier_1",
            split="in_cutoff",
            ape=0.20,
            upside=0.10,
            excess_12m=0.20,
            pred_g=0.14,
            true_g=0.10,
            hit_top1=False,
            hit_top3=False,
            yr_exact=False,
        ),
        _make_record(
            sid="N_2024",
            ticker="NVDA",
            input_mode="anonymized",
            tier="tier_2",
            split="in_cutoff",
            ape=0.08,
            upside=0.05,
            excess_12m=0.50,
            pred_g=1.12,
            true_g=1.10,
            hit_top1=True,
            hit_top3=True,
            yr_exact=True,
        ),
        _make_record(
            sid="N_2025",
            ticker="NVDA",
            input_mode="anonymized",
            tier="tier_2",
            split="post_cutoff",
            ape=0.08,
            upside=0.10,
            excess_12m=None,
            pred_g=0.42,
            true_g=None,
            hit_top1=True,
            hit_top3=True,
            yr_exact=True,
        ),
    ]
    report = compute_eval_report(records, experiment_id="t1", seed=42)

    gaps_by_stratum = {g.stratum: g for g in report.leakage_gaps}
    assert set(gaps_by_stratum.keys()) == {
        "overall",
        "tier_1",
        "tier_2",
        "in_cutoff",
        "post_cutoff",
    }

    assert gaps_by_stratum["tier_1"].valuation_mape_leakage_gap is not None
    assert abs(gaps_by_stratum["tier_1"].valuation_mape_leakage_gap - 0.15) < 1e-12

    assert gaps_by_stratum["tier_2"].valuation_mape_leakage_gap is not None
    assert abs(gaps_by_stratum["tier_2"].valuation_mape_leakage_gap - 0.03) < 1e-12

    overall_anon = next(m for m in report.overall_metrics if m.input_mode == "anonymized")
    assert overall_anon.entity_id_rate_top1 == 0.5
    assert overall_anon.year_id_rate_exact == 0.5
    assert overall_anon.t1_revenue_growth_err.n_valid == 3  # skipped N_2025 None truth
