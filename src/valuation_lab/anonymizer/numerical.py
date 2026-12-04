"""Scale-Invariant Numerical Perturbation: uniform k scaling, year shift, and 50bps rate bucket."""

from __future__ import annotations

import hashlib
import math
import random

from valuation_lab.schemas.anonymization import (
    AnonymizedFilingText,
    AnonymizedFiscalYearRecord,
    AnonymizedMarketAnchor,
    AnonymizedModelInput,
    MacroRateBucket,
)
from valuation_lab.schemas.financials import PointInTimeSnapshot


def sample_scale_factor(seed: int, snapshot_id: str) -> float:
    """Deterministically sample a random scale constant k away from 1.0.

    Samples uniformly from [0.15, 0.75] U [1.35, 8.50] using a hash-derived RNG
    so each (seed, snapshot_id) pair is completely reproducible and independent of ordering.
    """
    digest = hashlib.sha256(f"{seed}:scale:{snapshot_id}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    if rng.random() < 0.5:
        return round(rng.uniform(0.15, 0.75), 6)
    return round(rng.uniform(1.35, 8.50), 6)


def make_anonymous_id(seed: int, snapshot_id: str) -> str:
    """Generate a deterministic opaque entity identifier."""
    digest = hashlib.sha256(f"{seed}:anon_id:{snapshot_id}".encode()).hexdigest()
    return f"CORP_{digest[:8].upper()}"


def bucket_macro_rate(risk_free_rate_10y: float) -> MacroRateBucket:
    """Quantize exact daily 10Y Treasury yield into a 50bps bucket to block date reverse-lookup."""
    if risk_free_rate_10y < 0:
        raise ValueError(f"risk_free_rate_10y must be non-negative, got {risk_free_rate_10y}.")
    step = 0.005  # 50 bps
    lower = math.floor(risk_free_rate_10y / step) * step
    upper = lower + step
    midpoint = round((lower + upper) / 2.0, 6)
    bucket_label = f"{lower * 100:.2f}% - {upper * 100:.2f}%"

    if midpoint < 0.015:
        regime = "Ultra-Low Rate Environment"
    elif midpoint < 0.025:
        regime = "Low Rate Environment"
    elif midpoint < 0.035:
        regime = "Moderate Rate Environment"
    elif midpoint < 0.045:
        regime = "Elevated Rate Environment"
    else:
        regime = "Restrictive Rate Environment"

    return MacroRateBucket(
        bucket_label=bucket_label,
        regime_label=regime,
        midpoint_rate=midpoint,
    )


def scale_financial_input(
    snapshot: PointInTimeSnapshot,
    *,
    seed: int,
    scale_factor: float | None = None,
    scrubbed_text: AnonymizedFilingText | None = None,
) -> tuple[AnonymizedModelInput, float]:
    """Scale all absolute monetary figures by k, shift years to T-(N-1)...T, and bucket 10Y rate.

    Intentionally OMITS diluted_shares and share_price so share-count magnitude cannot act
    as an entity fingerprint. Valuation & implied upside operate strictly at Total Equity Value.
    """
    k = (
        scale_factor
        if scale_factor is not None
        else sample_scale_factor(seed, snapshot.snapshot_id)
    )
    if k <= 0:
        raise ValueError(f"scale_factor must be strictly positive, got {k}.")

    history = snapshot.model_input.history
    n_years = len(history)
    scaled_history: list[AnonymizedFiscalYearRecord] = []

    for idx, rec in enumerate(history):
        offset = (n_years - 1) - idx
        period_label = "T" if offset == 0 else f"T-{offset}"
        scaled_history.append(
            AnonymizedFiscalYearRecord(
                period_label=period_label,
                revenue=rec.revenue * k,
                operating_income=rec.operating_income * k,
                net_income=rec.net_income * k,
                operating_cash_flow=rec.operating_cash_flow * k,
                capex=rec.capex * k,
                cash_and_equivalents=rec.cash_and_equivalents * k,
                short_term_investments=rec.short_term_investments * k,
                total_debt=rec.total_debt * k,
            )
        )

    anchor = snapshot.model_input.market_anchor
    scaled_anchor = AnonymizedMarketAnchor(
        period_label="T",
        market_cap=anchor.market_cap * k,
        enterprise_value=anchor.enterprise_value * k,
    )

    rate_bucket = bucket_macro_rate(snapshot.model_input.macro_context.risk_free_rate_10y)

    text_obj = scrubbed_text or AnonymizedFilingText(
        business_summary=snapshot.model_input.filing_text.business_summary,
        mda_summary=snapshot.model_input.filing_text.mda_summary,
    )

    anon_input = AnonymizedModelInput(
        anonymous_id=make_anonymous_id(seed, snapshot.snapshot_id),
        sector=snapshot.company.sector,
        history=scaled_history,
        market_anchor=scaled_anchor,
        macro_rate_bucket=rate_bucket,
        filing_text=text_obj,
    )
    return anon_input, k
