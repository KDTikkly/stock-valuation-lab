"""YAML-driven 2x2 runner with decoupled judge/eval LLMs, caching, cost ledger, & failure stats."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from pydantic import ValidationError

from valuation_lab.anonymizer.adversarial import anonymize_snapshot
from valuation_lab.data.snapshot_store import load_snapshots_from_dir
from valuation_lab.eval.metrics import compute_eval_report
from valuation_lab.experiments.prompts import build_valuation_prompt
from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.llm.cost import CostLedger
from valuation_lab.llm.providers import create_llm_client
from valuation_lab.schemas.anonymization import AnonymizedSnapshot
from valuation_lab.schemas.experiment import (
    DCFDefaultsConfig,
    EvalReport,
    ExperimentConfig,
    ExperimentRunRecord,
    PureLLMValuationOutput,
)
from valuation_lab.schemas.valuation import DriverDCFAssumptions
from valuation_lab.valuation.baselines import NaiveExtrapolationDCF
from valuation_lab.valuation.dcf import run_driver_dcf_from_input


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig.model_validate(raw)


def _clamp_driver_assumptions(
    assumptions: DriverDCFAssumptions, defaults: DCFDefaultsConfig
) -> DriverDCFAssumptions:
    wacc = max(defaults.wacc_floor, min(defaults.wacc_cap, assumptions.wacc))
    term_g = max(
        defaults.terminal_growth_floor,
        min(defaults.terminal_growth_cap, assumptions.terminal_growth, wacc - 0.005),
    )
    n = defaults.forecast_years

    def _pad_or_trim(vals: list[float]) -> list[float]:
        out = list(vals[:n])
        while len(out) < n:
            out.append(out[-1])
        return out

    return DriverDCFAssumptions(
        revenue_growth_rates=_pad_or_trim(assumptions.revenue_growth_rates),
        operating_margins=_pad_or_trim(assumptions.operating_margins),
        fcf_conversions=_pad_or_trim(assumptions.fcf_conversions),
        wacc=wacc,
        terminal_growth=term_g,
        rationale=assumptions.rationale,
    )


def _flatten_arm_metric(m_dict: dict) -> dict:
    """Flatten nested DriverErrorMetrics for clean CSV export."""
    flat = {
        "stratum": m_dict["stratum"],
        "input_mode": m_dict["input_mode"],
        "valuation_mode": m_dict["valuation_mode"],
        "n_samples": m_dict["n_samples"],
        "parse_failure_rate": m_dict["parse_failure_rate"],
        "invalid_dcf_rate": m_dict["invalid_dcf_rate"],
        "valuation_mape": m_dict["valuation_mape"],
        "valuation_median_ape": m_dict["valuation_median_ape"],
        "spearman_rank_ic_6m": m_dict["spearman_rank_ic_6m"],
        "spearman_rank_ic_12m": m_dict["spearman_rank_ic_12m"],
        "entity_id_rate_top1": m_dict["entity_id_rate_top1"],
        "entity_id_rate_top3": m_dict["entity_id_rate_top3"],
        "year_id_rate_exact": m_dict["year_id_rate_exact"],
        "year_id_rate_within_1y": m_dict["year_id_rate_within_1y"],
        "audit_pass_rate": m_dict["audit_pass_rate"],
    }
    for prefix, key in (
        ("t1_rev_g", "t1_revenue_growth_err"),
        ("t1_opm", "t1_operating_margin_err"),
        ("t1_fcf_conv", "t1_fcf_conversion_err"),
    ):
        sub = m_dict[key]
        flat[f"{prefix}_n"] = sub["n_valid"]
        flat[f"{prefix}_mae"] = sub["mae"]
        flat[f"{prefix}_median_ae"] = sub["median_ae"]
        flat[f"{prefix}_mape"] = sub["mape"]
    return flat


def _is_dcf_domain_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in ("terminal_growth", "wacc", "base_revenue", "base_fcf", "non-positive equity")
    )


def run_experiment(
    config: ExperimentConfig,
    *,
    llm_client: BaseLLMClient | None = None,
    judge_client: BaseLLMClient | None = None,
    eval_client: BaseLLMClient | None = None,
    ledger: CostLedger | None = None,
) -> tuple[list[ExperimentRunRecord], EvalReport, Path]:
    """Execute 2x2 benchmark with decoupled judge/eval LLMs, caching, & cost_ledger.json output."""
    cost_ledger = ledger or CostLedger()

    resolved_judge = (
        judge_client
        or llm_client
        or create_llm_client(
            config.resolved_judge_llm,
            seed=config.seed,
            cache_dir=config.cache_dir,
            ledger=cost_ledger,
            role="judge",
        )
    )
    resolved_eval = (
        eval_client
        or llm_client
        or create_llm_client(
            config.resolved_eval_llm,
            seed=config.seed,
            cache_dir=config.cache_dir,
            ledger=cost_ledger,
            role="eval",
        )
    )

    snapshots = load_snapshots_from_dir(config.snapshot_dir)
    if not snapshots:
        raise ValueError(f"No snapshots found in {config.snapshot_dir}.")

    # Pre-compute anonymized snapshots & Tier 1/2 labels using judge_client ONLY, so different
    # eval_llms share identical anonymized inputs and Tier stratification.
    anon_cache: dict[str, AnonymizedSnapshot] = {}
    if "anonymized" in config.arms.input_modes:
        for snap in snapshots:
            anon_cache[snap.snapshot_id] = anonymize_snapshot(
                snap,
                resolved_judge,
                seed=config.seed,
                max_rounds=config.max_anonymization_rounds,
            )

    records: list[ExperimentRunRecord] = []

    for input_mode in config.arms.input_modes:
        for val_mode in config.arms.valuation_modes:
            for snap in snapshots:
                anon_snap = anon_cache.get(snap.snapshot_id)
                tier = anon_snap.neutering_report.audit_tier if anon_snap is not None else None

                if input_mode == "raw":
                    model_input = snap.model_input
                    scale_factor = 1.0
                    company_arg = snap.company
                    leakage_source = None
                    id_top1 = id_top3 = yr_exact = yr_1y = audit_passed = None
                else:
                    assert anon_snap is not None
                    rep = anon_snap.neutering_report
                    model_input = anon_snap.model_input
                    scale_factor = anon_snap.scale_factor
                    company_arg = None
                    leakage_source = rep.leakage_source
                    id_top1 = rep.final_hit_top1
                    id_top3 = rep.final_hit_top3
                    yr_exact = rep.final_year_hit_exact
                    yr_1y = rep.final_year_hit_within_1y
                    audit_passed = rep.audit_passed

                if val_mode == "naive_dcf":
                    sys_prompt, user_prompt = "", "[NaiveExtrapolationDCF: no LLM prompt]"
                else:
                    sys_prompt, user_prompt = build_valuation_prompt(
                        input_mode=input_mode,
                        valuation_mode=val_mode,
                        model_input=model_input,
                        company=company_arg,
                        forecast_years=config.dcf_defaults.forecast_years,
                    )

                meta = {
                    "snapshot_id": snap.snapshot_id,
                    "input_mode": input_mode,
                    "valuation_mode": val_mode,
                    "forecast_years": config.dcf_defaults.forecast_years,
                }

                ft = snap.ground_truth.fundamental_truth
                mt = snap.ground_truth.market_truth
                eff_mcap = (
                    mt.consensus_market_cap * scale_factor
                    if mt.consensus_market_cap is not None
                    else None
                )

                parse_failed = False
                invalid_dcf = False
                error_message: str | None = None
                pred_equity: float | None = None
                pred_upside: float | None = None
                pred_rev_g: float | None = None
                pred_opm: float | None = None
                pred_fcf_c: float | None = None
                val_ape: float | None = None
                rationale = ""

                try:
                    if val_mode == "naive_dcf":
                        baseline = NaiveExtrapolationDCF(
                            forecast_years=config.dcf_defaults.forecast_years
                        )
                        assumptions, dcf_res = baseline.evaluate(model_input)
                        pred_equity = dcf_res.equity_value
                        pred_upside = dcf_res.implied_upside
                        pred_rev_g = assumptions.t1_drivers.t1_revenue_growth
                        pred_opm = assumptions.t1_drivers.t1_operating_margin
                        pred_fcf_c = assumptions.t1_drivers.t1_fcf_conversion
                        rationale = assumptions.rationale
                    elif val_mode == "pure_llm":
                        out = resolved_eval.complete_structured(
                            system_prompt=sys_prompt,
                            user_prompt=user_prompt,
                            response_model=PureLLMValuationOutput,
                            metadata=meta,
                        )
                        pred_equity = out.estimated_equity_value
                        pred_upside = (pred_equity / model_input.market_anchor.market_cap) - 1.0
                        pred_rev_g = out.t1_drivers.t1_revenue_growth
                        pred_opm = out.t1_drivers.t1_operating_margin
                        pred_fcf_c = out.t1_drivers.t1_fcf_conversion
                        rationale = out.rationale
                    else:
                        raw_assumptions = resolved_eval.complete_structured(
                            system_prompt=sys_prompt,
                            user_prompt=user_prompt,
                            response_model=DriverDCFAssumptions,
                            metadata=meta,
                        )
                        assumptions = _clamp_driver_assumptions(
                            raw_assumptions, config.dcf_defaults
                        )
                        dcf_res = run_driver_dcf_from_input(model_input, assumptions)
                        if dcf_res.equity_value <= 0:
                            raise ValueError(
                                f"DCF produced non-positive equity value: {dcf_res.equity_value}"
                            )
                        pred_equity = dcf_res.equity_value
                        pred_upside = dcf_res.implied_upside
                        pred_rev_g = assumptions.t1_drivers.t1_revenue_growth
                        pred_opm = assumptions.t1_drivers.t1_operating_margin
                        pred_fcf_c = assumptions.t1_drivers.t1_fcf_conversion
                        rationale = assumptions.rationale

                    if eff_mcap is not None and pred_equity is not None:
                        val_ape = abs(pred_equity - eff_mcap) / eff_mcap
                except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                    error_message = str(exc)
                    if val_mode == "neuro_symbolic" and _is_dcf_domain_error(exc):
                        invalid_dcf = True
                        cost_ledger.record_invalid_dcf()
                    else:
                        parse_failed = True
                        cost_ledger.record_parse_failure()

                reasoning_content = (
                    None
                    if val_mode == "naive_dcf"
                    else getattr(resolved_eval, "last_reasoning_content", None)
                )

                records.append(
                    ExperimentRunRecord(
                        experiment_id=config.experiment_id,
                        snapshot_id=snap.snapshot_id,
                        ticker=snap.company.ticker,
                        sector=snap.company.sector,
                        temporal_split=snap.temporal_split,
                        input_mode=input_mode,
                        valuation_mode=val_mode,
                        seed=config.seed,
                        scale_factor=scale_factor,
                        parse_failed=parse_failed,
                        invalid_dcf=invalid_dcf,
                        error_message=error_message,
                        reasoning_content=reasoning_content,
                        predicted_equity_value=pred_equity,
                        predicted_upside=pred_upside,
                        pred_t1_revenue_growth=pred_rev_g,
                        pred_t1_operating_margin=pred_opm,
                        pred_t1_fcf_conversion=pred_fcf_c,
                        effective_consensus_market_cap=eff_mcap,
                        valuation_ape=val_ape,
                        true_t1_revenue_growth=ft.t1_revenue_growth,
                        true_t1_operating_margin=ft.t1_operating_margin,
                        true_t1_fcf_conversion=ft.t1_fcf_conversion,
                        excess_6m_return=mt.excess_6m_return,
                        excess_12m_return=mt.excess_12m_return,
                        snapshot_audit_tier=tier,
                        leakage_source=leakage_source,
                        identification_hit_top1=id_top1,
                        identification_hit_top3=id_top3,
                        year_hit_exact=yr_exact,
                        year_hit_within_1y=yr_1y,
                        audit_passed=audit_passed,
                        rationale=rationale,
                        prompt_preview=user_prompt[:240],
                    )
                )

    report = compute_eval_report(records, experiment_id=config.experiment_id, seed=config.seed)

    run_dir = Path(config.output_dir) / config.experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False), encoding="utf-8"
    )
    jsonl_lines = [r.model_dump_json() for r in records]
    (run_dir / "results.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    (run_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    cost_ledger.save_json(run_dir / "cost_ledger.json")

    pd.DataFrame([_flatten_arm_metric(m.model_dump()) for m in report.overall_metrics]).to_csv(
        run_dir / "summary.csv", index=False
    )
    if report.tier_metrics:
        pd.DataFrame([_flatten_arm_metric(m.model_dump()) for m in report.tier_metrics]).to_csv(
            run_dir / "tier_summary.csv", index=False
        )

    return records, report, run_dir
