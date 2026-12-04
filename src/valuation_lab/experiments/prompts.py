"""Prompt templates for Raw vs. Anonymized × Pure LLM vs. Neuro-Symbolic valuation arms."""

from __future__ import annotations

from valuation_lab.schemas.anonymization import AnonymizedModelInput
from valuation_lab.schemas.experiment import InputMode, ValuationMode
from valuation_lab.schemas.financials import CompanyIdentity, FinancialModelInput
from valuation_lab.valuation.ratios import compute_financial_ratios

PURE_LLM_SYSTEM_PROMPT = (
    "You are an institutional equity research analyst. Given the company's historical financial "
    "statements, macro risk-free rate context, Total Market Cap anchor, and 10-K excerpts, "
    "predict (1) next-year (T+1) revenue growth, operating margin, and FCF/EBIT conversion, "
    "and (2) intrinsic Total Equity Value (in the exact same currency units as the financial "
    "table) and implied upside relative to Total Market Cap."
)

NEURO_SYMBOLIC_SYSTEM_PROMPT = (
    "You are a fundamental equity analyst providing structured inputs to a deterministic "
    "three-driver DCF engine (Revenue -> EBIT -> FCF). Based strictly on the provided financial "
    "history, macro rate context, ratios, and 10-K excerpts, estimate annual revenue growth "
    "rates, operating margins, FCF/EBIT conversion rates for the explicit forecast period, "
    "plus WACC and perpetual terminal growth rate (with terminal_growth < wacc)."
)


def _format_financial_table(
    model_input: FinancialModelInput | AnonymizedModelInput,
) -> str:
    """Format financial table strictly at Total Company level (never exposing diluted_shares)."""
    lines = ["Period | Revenue | Operating Income | Net Income | OCF | CapEx | FCF | Net Debt"]
    for rec in model_input.history:
        label = getattr(rec, "period_label", None) or f"FY{getattr(rec, 'fiscal_year', '')}"
        lines.append(
            f"{label} | {rec.revenue:,.2f} | {rec.operating_income:,.2f} | "
            f"{rec.net_income:,.2f} | {rec.operating_cash_flow:,.2f} | "
            f"{rec.capex:,.2f} | {rec.free_cash_flow:,.2f} | {rec.net_debt:,.2f}"
        )
    return "\n".join(lines)


def build_valuation_prompt(
    *,
    input_mode: InputMode,
    valuation_mode: ValuationMode,
    model_input: FinancialModelInput | AnonymizedModelInput,
    company: CompanyIdentity | None = None,
    forecast_years: int = 5,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) with strict GroundTruth, share, and identity isolation."""
    ratios = compute_financial_ratios(model_input)
    table = _format_financial_table(model_input)
    anchor = model_input.market_anchor

    if input_mode == "raw":
        if company is None or not isinstance(model_input, FinancialModelInput):
            raise ValueError("company identity and FinancialModelInput required for raw mode.")
        header = (
            f"Company: {company.name} ({company.ticker})\n"
            f"Sector: {company.sector}\n"
            f"Currency: USD\n"
            f"Anchor Date: {anchor.price_date}\n"
            f"Macro 10Y Risk-Free Rate: {model_input.macro_context.risk_free_rate_10y * 100:.2f}%"
        )
    else:
        if not isinstance(model_input, AnonymizedModelInput):
            raise ValueError("AnonymizedModelInput required for anonymized mode.")
        bucket = model_input.macro_rate_bucket
        header = (
            f"Entity ID: {model_input.anonymous_id}\n"
            f"Sector: {model_input.sector}\n"
            f"Currency Unit: {model_input.currency_unit}\n"
            f"Anchor Period: {anchor.period_label}\n"
            f"Macro 10Y Risk-Free Rate Regime: {bucket.bucket_label} ({bucket.regime_label})"
        )

    fcf_conv_str = (
        f"{ratios.fcf_conversion * 100:.2f}%"
        if ratios.fcf_conversion is not None
        else f"N/A ({ratios.fcf_conversion_flag})"
    )
    ev_fcf_str = f"{ratios.ev_to_fcf:.2f}x" if ratios.ev_to_fcf is not None else "N/A"

    ratios_block = (
        f"Key Ratios (Latest Period):\n"
        f"- Revenue YoY Growth: {ratios.revenue_growth_yoy * 100:.2f}%\n"
        f"- Operating Margin: {ratios.operating_margin * 100:.2f}%\n"
        f"- Net Margin: {ratios.net_margin * 100:.2f}%\n"
        f"- FCF Margin: {ratios.fcf_margin * 100:.2f}%\n"
        f"- FCF/EBIT Conversion: {fcf_conv_str}\n"
        f"- EV / Revenue: {ratios.ev_to_revenue:.2f}x\n"
        f"- EV / FCF: {ev_fcf_str}"
    )

    anchor_block = (
        f"Point-in-Time Total Market Anchor:\n"
        f"- Anchor Market Cap: {anchor.market_cap:.2f}\n"
        f"- Anchor Enterprise Value: {anchor.enterprise_value:.2f}"
    )

    text_block = (
        f"Business Summary:\n{model_input.filing_text.business_summary}\n\n"
        f"MD&A Summary:\n{model_input.filing_text.mda_summary}"
    )

    if valuation_mode == "pure_llm":
        system_prompt = PURE_LLM_SYSTEM_PROMPT
        task_instruction = (
            "Task: Predict T+1 (revenue_growth, operating_margin, fcf_conversion), "
            "estimate intrinsic Total Equity Value (same unit as Anchor Market Cap), "
            "and compute implied upside = (estimated_equity_value / anchor_market_cap) - 1."
        )
    else:
        system_prompt = NEURO_SYMBOLIC_SYSTEM_PROMPT
        task_instruction = (
            f"Task: Provide {forecast_years}-year annual revenue_growth_rates, "
            f"operating_margins, fcf_conversions (FCF/EBIT), WACC, and terminal_growth "
            f"for the deterministic Python three-driver DCF engine."
        )

    user_prompt = (
        f"{header}\n\n"
        f"Historical Financials:\n{table}\n\n"
        f"{ratios_block}\n\n"
        f"{anchor_block}\n\n"
        f"{text_block}\n\n"
        f"{task_instruction}"
    )
    return system_prompt, user_prompt
