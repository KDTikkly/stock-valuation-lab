"""Milestone 3 integration tests: 2x2 mock reproducibility, Tier 1/2 split, & prompt isolation."""

from __future__ import annotations

import re
from pathlib import Path

from valuation_lab.data.snapshot_store import load_snapshots_from_dir
from valuation_lab.experiments.runner import load_experiment_config, run_experiment
from valuation_lab.llm.mock import MockLLMClient


def test_e2e_2x2_mock_reproducibility_stratification_and_prompt_isolation(tmp_path: Path) -> None:
    """Run full 2x2 benchmark twice with MockLLMClient; verify byte determinism & zero leakage."""
    cfg1 = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg1.output_dir = str(tmp_path / "run1")

    cfg2 = load_experiment_config("configs/exp_2x2_mock.yaml")
    cfg2.output_dir = str(tmp_path / "run2")

    client1 = MockLLMClient(seed=cfg1.seed)
    client2 = MockLLMClient(seed=cfg2.seed)

    records1, report1, dir1 = run_experiment(cfg1, llm_client=client1)
    records2, report2, dir2 = run_experiment(cfg2, llm_client=client2)

    # 8 fixtures × 2 input_modes × 3 valuation_modes (pure_llm, neuro_symbolic, naive_dcf) = 48
    assert len(records1) == 48
    assert len(report1.overall_metrics) == 6

    # NaiveExtrapolationDCF baseline must have exact Leakage Gap == 0.0
    overall_naive_gap = next(
        g
        for g in report1.leakage_gaps
        if g.stratum == "overall" and g.valuation_mode == "naive_dcf"
    )
    assert overall_naive_gap.valuation_mape_leakage_gap is not None
    assert abs(overall_naive_gap.valuation_mape_leakage_gap) < 1e-12

    # Both Tier 1 (conventional) & Tier 2 (NVDA profile_fingerprint) populated
    tier_strata = {m.stratum for m in report1.tier_metrics}
    assert tier_strata == {"tier_1", "tier_2"}

    # Both in_cutoff & post_cutoff temporal splits populated
    temporal_strata = {m.stratum for m in report1.temporal_metrics}
    assert temporal_strata == {"in_cutoff", "post_cutoff"}

    # All expected output files exist
    for fname in ("config.yaml", "results.jsonl", "report.json", "summary.csv", "tier_summary.csv"):
        assert (dir1 / fname).exists()

    # Byte-identical deterministic reproducibility across identical seeds
    assert report1.model_dump_json() == report2.model_dump_json()
    for fname in ("results.jsonl", "summary.csv", "tier_summary.csv", "report.json"):
        assert (dir1 / fname).read_text(encoding="utf-8") == (
            dir2 / fname
        ).read_text(encoding="utf-8")

    # STRICT PROMPT ISOLATION CHECK:
    # No raw ticker, company name, diluted_shares, share_price, exact 10Y rate, or GroundTruth
    snapshots = {s.snapshot_id: s for s in load_snapshots_from_dir("data/fixtures")}
    anon_prompts = [
        p
        for p in client1.recorded_prompts
        if p["kind"] in {"PureLLMValuationOutput", "DriverDCFAssumptions"}
        and p["metadata"].get("input_mode") == "anonymized"
    ]
    assert len(anon_prompts) == 16  # 8 snapshots × 2 valuation modes

    for call in anon_prompts:
        snap = snapshots[call["metadata"]["snapshot_id"]]
        prompt_text = call["user_prompt"]
        assert snap.company.ticker not in prompt_text
        assert snap.company.name not in prompt_text
        assert "diluted_shares" not in prompt_text.lower()
        assert "share_price" not in prompt_text.lower()
        assert "t1_revenue_growth" not in prompt_text
        assert "excess_12m_return" not in prompt_text
        assert "consensus_market_cap" not in prompt_text
        assert re.search(r"\b202[1-5]\b", prompt_text) is None

        # Unscaled latest revenue & exact daily 10Y Treasury yield must not appear
        raw_rev_str = f"{snap.model_input.latest.revenue:,.2f}"
        assert raw_rev_str not in prompt_text
        exact_rf = f"{snap.model_input.macro_context.risk_free_rate_10y * 100:.2f}%"
        if snap.model_input.macro_context.risk_free_rate_10y * 100 % 0.5 != 0:
            assert exact_rf not in prompt_text
