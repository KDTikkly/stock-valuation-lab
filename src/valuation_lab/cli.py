"""Unified CLI for stock-valuation-lab (fetch / anonymize / audit / run-exp)."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import yaml

from valuation_lab.anonymizer.adversarial import anonymize_snapshot
from valuation_lab.data.filing_text import fetch_and_extract_10k_excerpts
from valuation_lab.data.market_data import align_market_prices, fetch_yfinance_history
from valuation_lab.data.sec_edgar import (
    extract_point_in_time_financials,
    extract_t1_fundamental_ground_truth,
    fetch_companyfacts,
    load_xbrl_tag_map,
)
from valuation_lab.data.snapshot_store import (
    assign_temporal_split,
    load_snapshot,
    save_snapshot,
    save_snapshots_parquet_index,
)
from valuation_lab.experiments.runner import load_experiment_config, run_experiment
from valuation_lab.llm.providers import create_llm_client
from valuation_lab.schemas.experiment import LLMConfig
from valuation_lab.schemas.financials import (
    CompanyIdentity,
    FilingTextExcerpt,
    FinancialModelInput,
    PointInTimeSnapshot,
    ValuationGroundTruth,
)


def _cmd_fetch(args: argparse.Namespace) -> None:
    with Path(args.universe).open("r", encoding="utf-8") as f:
        uni = yaml.safe_load(f)
    tag_map = load_xbrl_tag_map(args.tag_map)
    target_fy = int(uni["fiscal_year"])
    cutoff_dt = date.fromisoformat(str(uni.get("knowledge_cutoff_date", "2024-03-01")))
    target_years = [target_fy - 2, target_fy - 1, target_fy]

    snapshots: list[PointInTimeSnapshot] = []
    for comp in uni["companies"]:
        identity = CompanyIdentity.model_validate(comp)
        facts = fetch_companyfacts(identity.cik, user_agent=args.user_agent)
        us_gaap = facts.get("facts", {}).get("us-gaap", {})
        filing_dates: list[date] = []
        for tag in tag_map["duration_fields"]["revenue"]["tags"]:
            for entry in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
                end_str = str(entry.get("end", ""))
                if entry.get("form") == "10-K" and end_str.startswith(str(target_fy)):
                    if entry.get("filed"):
                        filing_dates.append(date.fromisoformat(entry["filed"][:10]))
            if filing_dates:
                break
        if not filing_dates:
            print(f"[SKIP] Missing 10-K filing_date for {identity.ticker} FY{target_fy}")
            continue
        filing_dt = min(filing_dates)
        history, provenance = extract_point_in_time_financials(
            facts,
            target_fiscal_years=target_years,
            as_of_filing_date=filing_dt,
            tag_map=tag_map,
        )
        latest = history[-1]
        t1_truth = extract_t1_fundamental_ground_truth(
            facts,
            base_fy=target_fy,
            base_filing_date=filing_dt,
            base_revenue=latest.revenue,
            tag_map=tag_map,
        )
        start_dt = filing_dt - timedelta(days=14)
        end_dt = filing_dt + timedelta(days=380)
        price_df = fetch_yfinance_history(identity.ticker, start_date=start_dt, end_date=end_dt)
        etf_df = fetch_yfinance_history(identity.sector_etf, start_date=start_dt, end_date=end_dt)
        tnx_df = fetch_yfinance_history("^TNX", start_date=start_dt, end_date=filing_dt)

        anchor, macro, market_truth = align_market_prices(
            price_df,
            filing_date=filing_dt,
            diluted_shares=latest.diluted_shares,
            net_debt=latest.net_debt,
            sector_etf=identity.sector_etf,
            etf_price_df=etf_df,
            treasury_10y_df=tnx_df,
        )
        try:
            filing_excerpt = fetch_and_extract_10k_excerpts(
                identity.cik,
                target_fy,
                user_agent=args.user_agent,
                cache_dir=Path(args.out_dir) / "filings",
            )
        except Exception as exc:
            print(
                f"[WARN] 10-K HTML extraction failed for {identity.ticker}: {exc}; using summary."
            )
            filing_excerpt = FilingTextExcerpt(
                business_summary=(
                    f"{identity.name} ({identity.ticker}) operates in the "
                    f"{identity.sector} sector."
                ),
                mda_summary=(
                    f"In fiscal {target_fy}, {identity.name} reported revenue of "
                    f"${latest.revenue / 1e9:.1f} billion."
                ),
            )

        snap = PointInTimeSnapshot(
            snapshot_id=f"{identity.ticker}_{target_fy}",
            company=identity,
            fiscal_year=target_fy,
            filing_date=filing_dt,
            temporal_split=assign_temporal_split(filing_dt, cutoff_dt),
            model_input=FinancialModelInput(
                history=history,
                market_anchor=anchor,
                macro_context=macro,
                filing_text=filing_excerpt,
                provenance=provenance,
            ),
            ground_truth=ValuationGroundTruth(
                fundamental_truth=t1_truth,
                market_truth=market_truth,
            ),
        )
        out_path = save_snapshot(snap, args.out_dir)
        snapshots.append(snap)
        print(f"[OK] Saved {snap.snapshot_id} ({snap.temporal_split}) -> {out_path}")

    if snapshots:
        idx_path = save_snapshots_parquet_index(
            snapshots, Path(args.out_dir) / "snapshots_index.parquet"
        )
        print(f"[OK] Wrote Parquet index -> {idx_path}")


def _cmd_anonymize(args: argparse.Namespace) -> None:
    snap = load_snapshot(args.snapshot)
    client = create_llm_client(LLMConfig(provider=args.provider, model=args.model), seed=args.seed)
    anon = anonymize_snapshot(snap, client, seed=args.seed, max_rounds=args.max_rounds)
    print(anon.model_dump_json(indent=2))


def _cmd_audit(args: argparse.Namespace) -> None:
    snap = load_snapshot(args.snapshot)
    client = create_llm_client(LLMConfig(provider=args.provider, model=args.model), seed=args.seed)
    anon = anonymize_snapshot(snap, client, seed=args.seed, max_rounds=args.max_rounds)
    rep = anon.neutering_report
    summary = {
        "snapshot_id": anon.snapshot_id,
        "anonymous_id": anon.model_input.anonymous_id,
        "seed": anon.seed,
        "scale_factor": anon.scale_factor,
        "macro_rate_bucket": anon.model_input.macro_rate_bucket.model_dump(),
        "audit_tier": rep.audit_tier,
        "leakage_source": rep.leakage_source,
        "text_probe_passed": rep.text_probe_passed,
        "audit_passed": rep.audit_passed,
        "rounds_executed": rep.rounds_executed,
        "final_hit_top1": rep.final_hit_top1,
        "final_hit_top3": rep.final_hit_top3,
        "final_year_hit_exact": rep.final_year_hit_exact,
        "final_year_hit_within_1y": rep.final_year_hit_within_1y,
        "full_modal_prediction": rep.full_modal_audit.judge_prediction.model_dump(),
        "neutered_business_summary": anon.model_input.filing_text.business_summary,
        "neutered_mda_summary": anon.model_input.filing_text.mda_summary,
    }
    print(json.dumps(summary, indent=2))


def _cmd_run_exp(args: argparse.Namespace) -> None:
    cfg = load_experiment_config(args.config)
    if args.cache_dir:
        cfg.cache_dir = args.cache_dir
    if args.output_dir:
        cfg.output_dir = args.output_dir
    records, report, run_dir = run_experiment(cfg)
    print(f"Completed experiment '{cfg.experiment_id}' ({len(records)} runs) -> {run_dir}")
    print(json.dumps(report.model_dump(), indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="valuation-lab",
        description="Anti-Leakage Corporate Valuation Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch Point-in-Time SEC EDGAR + yfinance snapshots")
    p_fetch.add_argument("--universe", default="configs/universe_v01.yaml")
    p_fetch.add_argument("--tag-map", default="configs/xbrl_tag_map.yaml")
    p_fetch.add_argument("--out-dir", default="data/snapshots")
    p_fetch.add_argument("--user-agent", default="stock-valuation-lab research@example.com")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_anon = sub.add_parser("anonymize", help="Run dual anti-leakage anonymizer on a snapshot")
    p_anon.add_argument("--snapshot", required=True)
    p_anon.add_argument("--seed", type=int, default=42)
    p_anon.add_argument("--max-rounds", type=int, default=3)
    p_anon.add_argument(
        "--provider", choices=["mock", "openai", "deepseek", "gemini"], default="mock"
    )
    p_anon.add_argument("--model", default="mock-valuation-v1")
    p_anon.set_defaults(func=_cmd_anonymize)

    p_audit = sub.add_parser(
        "audit", help="Run Dual-Probe Tier 1/2 Fingerprint Audit and print summary"
    )
    p_audit.add_argument("--snapshot", required=True)
    p_audit.add_argument("--seed", type=int, default=42)
    p_audit.add_argument("--max-rounds", type=int, default=3)
    p_audit.add_argument(
        "--provider", choices=["mock", "openai", "deepseek", "gemini"], default="mock"
    )
    p_audit.add_argument("--model", default="mock-valuation-v1")
    p_audit.set_defaults(func=_cmd_audit)

    p_exp = sub.add_parser("run-exp", help="Run YAML-configured 2x2 valuation benchmark")
    p_exp.add_argument("--config", default="configs/exp_2x2_mock.yaml")
    p_exp.add_argument("--cache-dir", default=None, help="Override LLM response cache directory")
    p_exp.add_argument("--output-dir", default=None, help="Override experiment output directory")
    p_exp.set_defaults(func=_cmd_run_exp)

    parsed = parser.parse_args(argv)
    parsed.func(parsed)


if __name__ == "__main__":
    main()
