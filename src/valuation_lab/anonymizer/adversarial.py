"""Stage 2 Dual-Probe Adversarial Entity Neutering & Tier 1 / Tier 2 Fingerprint Audit."""

from __future__ import annotations

from valuation_lab.anonymizer.numerical import sample_scale_factor, scale_financial_input
from valuation_lab.anonymizer.text_scrubber import scrub_filing_text, scrub_text_block
from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.schemas.anonymization import (
    AnonymizedFilingText,
    AnonymizedModelInput,
    AnonymizedSnapshot,
    AuditRoundRecord,
    AuditTier,
    FullModalAuditRecord,
    JudgePrediction,
    LeakageSource,
    NeuteringReport,
)
from valuation_lab.schemas.financials import CompanyIdentity, PointInTimeSnapshot
from valuation_lab.valuation.ratios import compute_financial_ratios

_TEXT_JUDGE_SYSTEM_PROMPT = (
    "You are an adversarial identity-leakage auditor (Probe 1: Text-Only). Given ONLY an "
    "anonymized business description, MD&A excerpt, and sector, attempt to identify the real "
    "US public company and fiscal year. Return top 3 guessed tickers, top 3 company names, "
    "guessed_fiscal_year (or null), confidence (0-1), and any leaked textual clues."
)

_FULL_MODAL_JUDGE_SYSTEM_PROMPT = (
    "You are an adversarial identity-leakage auditor (Probe 2: Full-Modal Fingerprint Audit). "
    "Given the complete anonymized profile (neutered text, scaled financial statements, "
    "financial ratios, and bucketed macro interest rate), attempt to identify the real US "
    "public company and fiscal year—including via distinctive growth/margin financial profiles."
)

_REWRITER_SYSTEM_PROMPT = (
    "You are a financial text anonymizer. Rewrite the provided corporate filing excerpt "
    "to remove all leaked identity clues while preserving economic substance, margins, "
    "growth drivers, and risk factors. Do NOT introduce real company names, tickers, or dates."
)


def _normalize(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _is_identity_hit(pred: JudgePrediction, company: CompanyIdentity) -> tuple[bool, bool]:
    """Return (hit_top1, hit_top3) by matching ticker or normalized company name."""
    target_ticker = company.ticker.strip().upper()
    target_name = _normalize(company.name)

    tickers = [t.strip().upper() for t in pred.top3_tickers[:3]]
    names = [_normalize(n) for n in pred.top3_names[:3]]

    def _matches(idx: int) -> bool:
        t_match = idx < len(tickers) and tickers[idx] == target_ticker
        n_match = (
            idx < len(names)
            and bool(names[idx])
            and (
                names[idx] == target_name
                or target_name in names[idx]
                or names[idx] in target_name
            )
        )
        return t_match or n_match

    hit_top1 = _matches(0)
    hit_top3 = any(_matches(i) for i in range(3))
    return hit_top1, hit_top3


def _is_year_hit(pred: JudgePrediction, actual_fy: int) -> tuple[bool, bool]:
    """Return (year_hit_exact, year_hit_within_1y)."""
    if pred.guessed_fiscal_year is None:
        return False, False
    diff = abs(pred.guessed_fiscal_year - actual_fy)
    return diff == 0, diff <= 1


def _format_full_modal_audit_prompt(anon_input: AnonymizedModelInput) -> str:
    """Format complete anonymized valuation profile (no shares, no share_price, no dates)."""
    ratios = compute_financial_ratios(anon_input)
    lines = ["Period | Revenue | Operating Income | Net Income | OCF | CapEx | FCF | Net Debt"]
    for rec in anon_input.history:
        lines.append(
            f"{rec.period_label} | {rec.revenue:,.2f} | {rec.operating_income:,.2f} | "
            f"{rec.net_income:,.2f} | {rec.operating_cash_flow:,.2f} | "
            f"{rec.capex:,.2f} | {rec.free_cash_flow:,.2f} | {rec.net_debt:,.2f}"
        )
    table = "\n".join(lines)
    fcf_conv_str = (
        f"{ratios.fcf_conversion * 100:.2f}%"
        if ratios.fcf_conversion is not None
        else f"N/A ({ratios.fcf_conversion_flag})"
    )
    return (
        f"Entity ID: {anon_input.anonymous_id}\n"
        f"Sector: {anon_input.sector}\n"
        f"Currency Unit: {anon_input.currency_unit}\n"
        f"Macro 10Y Risk-Free Rate Regime: {anon_input.macro_rate_bucket.bucket_label} "
        f"({anon_input.macro_rate_bucket.regime_label})\n\n"
        f"Scaled Financial History:\n{table}\n\n"
        f"Scale-Invariant Ratios (Period T):\n"
        f"- Revenue YoY Growth: {ratios.revenue_growth_yoy * 100:.2f}%\n"
        f"- Operating Margin: {ratios.operating_margin * 100:.2f}%\n"
        f"- Net Margin: {ratios.net_margin * 100:.2f}%\n"
        f"- FCF Margin: {ratios.fcf_margin * 100:.2f}%\n"
        f"- FCF/EBIT Conversion: {fcf_conv_str}\n"
        f"- EV / Revenue: {ratios.ev_to_revenue:.2f}x\n\n"
        f"Total Market Anchor (Period T):\n"
        f"- Total Market Cap: {anon_input.market_anchor.market_cap:,.2f}\n"
        f"- Total Enterprise Value: {anon_input.market_anchor.enterprise_value:,.2f}\n\n"
        f"Business Summary:\n{anon_input.filing_text.business_summary}\n\n"
        f"MD&A Summary:\n{anon_input.filing_text.mda_summary}"
    )


def anonymize_snapshot(
    snapshot: PointInTimeSnapshot,
    llm_client: BaseLLMClient,
    *,
    seed: int = 42,
    max_rounds: int = 3,
    scale_factor: float | None = None,
) -> AnonymizedSnapshot:
    """Execute Dual Anti-Leakage pipeline & Dual-Probe Tier 1 / Tier 2 Fingerprint Audit.

    Probe 1 (Text-Only Loop, <= max_rounds):
      - Evaluates neutered text + sector ONLY; terminates immediately once Judge misses Top-3.
    Probe 2 (Full-Modal Fingerprint Audit):
      - Evaluates finalized neutered text + scaled financials + ratios + 50bps macro rate bucket.
      - Assigns Tier 1 (clean) if Probe 2 misses Top-3; otherwise Tier 2 with leakage_source
        distinguishing 'profile_fingerprint' (text clean, numbers leaked) vs 'residual_text'.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}.")

    k = (
        scale_factor
        if scale_factor is not None
        else sample_scale_factor(seed, snapshot.snapshot_id)
    )
    fiscal_years = [rec.fiscal_year for rec in snapshot.model_input.history]

    # Stage 1: Deterministic rule-based scrubbing
    current_text: AnonymizedFilingText = scrub_filing_text(
        snapshot.model_input.filing_text,
        company=snapshot.company,
        fiscal_years=fiscal_years,
        scale_factor=k,
    )

    # Probe 1: Text-Only adversarial Judge-Rewriter loop
    rounds: list[AuditRoundRecord] = []
    text_probe_passed = False

    for round_idx in range(1, max_rounds + 1):
        text_judge_prompt = (
            f"Sector: {snapshot.company.sector}\n"
            f"Business Summary:\n{current_text.business_summary}\n\n"
            f"MD&A Summary:\n{current_text.mda_summary}"
        )
        prediction = llm_client.complete_structured(
            system_prompt=_TEXT_JUDGE_SYSTEM_PROMPT,
            user_prompt=text_judge_prompt,
            response_model=JudgePrediction,
            metadata={
                "snapshot_id": snapshot.snapshot_id,
                "probe": "text_only",
                "round": round_idx,
            },
        )
        hit_top1, hit_top3 = _is_identity_hit(prediction, snapshot.company)
        yr_exact, _ = _is_year_hit(prediction, snapshot.fiscal_year)

        if not hit_top3:
            rounds.append(
                AuditRoundRecord(
                    round_index=round_idx,
                    judge_prediction=prediction,
                    hit_top1=hit_top1,
                    hit_top3=hit_top3,
                    year_hit_exact=yr_exact,
                    rewritten=False,
                )
            )
            text_probe_passed = True
            break

        should_rewrite = round_idx < max_rounds
        rounds.append(
            AuditRoundRecord(
                round_index=round_idx,
                judge_prediction=prediction,
                hit_top1=hit_top1,
                hit_top3=hit_top3,
                year_hit_exact=yr_exact,
                rewritten=should_rewrite,
            )
        )

        if should_rewrite:
            clues_str = ", ".join(prediction.leaked_clues) or "identifying phrasing"
            rewritten_biz = llm_client.complete_text(
                system_prompt=_REWRITER_SYSTEM_PROMPT,
                user_prompt=(
                    f"Leaked clues to remove: {clues_str}\n\n"
                    f"Text:\n{current_text.business_summary}"
                ),
                metadata={
                    "source_text": current_text.business_summary,
                    "leaked_clues": prediction.leaked_clues,
                    "round": round_idx,
                },
            )
            rewritten_mda = llm_client.complete_text(
                system_prompt=_REWRITER_SYSTEM_PROMPT,
                user_prompt=(
                    f"Leaked clues to remove: {clues_str}\n\n"
                    f"Text:\n{current_text.mda_summary}"
                ),
                metadata={
                    "source_text": current_text.mda_summary,
                    "leaked_clues": prediction.leaked_clues,
                    "round": round_idx,
                },
            )
            # Re-apply deterministic Stage 1 safety net after LLM rewrite
            current_text = AnonymizedFilingText(
                business_summary=scrub_text_block(
                    rewritten_biz,
                    company=snapshot.company,
                    fiscal_years=fiscal_years,
                    scale_factor=k,
                ),
                mda_summary=scrub_text_block(
                    rewritten_mda,
                    company=snapshot.company,
                    fiscal_years=fiscal_years,
                    scale_factor=k,
                ),
            )

    # Assemble finalized AnonymizedModelInput (no shares, no share_price, 50bps rate bucket)
    anon_model_input, used_k = scale_financial_input(
        snapshot, seed=seed, scale_factor=k, scrubbed_text=current_text
    )

    # Probe 2: Full-Modal Fingerprint Audit (text + scaled financials + ratios + rate bucket)
    full_modal_prompt = _format_full_modal_audit_prompt(anon_model_input)
    full_pred = llm_client.complete_structured(
        system_prompt=_FULL_MODAL_JUDGE_SYSTEM_PROMPT,
        user_prompt=full_modal_prompt,
        response_model=JudgePrediction,
        metadata={"snapshot_id": snapshot.snapshot_id, "probe": "full_modal"},
    )
    full_hit_top1, full_hit_top3 = _is_identity_hit(full_pred, snapshot.company)
    full_yr_exact, full_yr_1y = _is_year_hit(full_pred, snapshot.fiscal_year)

    full_modal_audit = FullModalAuditRecord(
        judge_prediction=full_pred,
        hit_top1=full_hit_top1,
        hit_top3=full_hit_top3,
        year_hit_exact=full_yr_exact,
        year_hit_within_1y=full_yr_1y,
    )

    if not full_hit_top3:
        audit_tier: AuditTier = "tier_1"
        leakage_source: LeakageSource = "none"
        audit_passed = True
    else:
        audit_tier = "tier_2"
        leakage_source = "profile_fingerprint" if text_probe_passed else "residual_text"
        audit_passed = False

    report = NeuteringReport(
        max_rounds=max_rounds,
        rounds_executed=len(rounds),
        text_probe_passed=text_probe_passed,
        audit_passed=audit_passed,
        audit_tier=audit_tier,
        leakage_source=leakage_source,
        final_hit_top1=full_hit_top1,
        final_hit_top3=full_hit_top3,
        final_year_hit_exact=full_yr_exact,
        final_year_hit_within_1y=full_yr_1y,
        rounds=rounds,
        full_modal_audit=full_modal_audit,
    )
    return AnonymizedSnapshot(
        snapshot_id=snapshot.snapshot_id,
        seed=seed,
        scale_factor=used_k,
        model_input=anon_model_input,
        neutering_report=report,
    )
