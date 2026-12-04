"""Point-in-Time price, SPDR sector ETF, and 10Y Treasury alignment via yfinance."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from valuation_lab.schemas.financials import (
    MacroRateContext,
    MarketAnchor,
    MarketGroundTruth,
)


def fetch_yfinance_history(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    """Download historical daily adjusted prices for a stock, sector ETF, or ^TNX via yfinance."""
    hist = yf.Ticker(ticker).history(
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=5)).isoformat(),
        auto_adjust=True,
    )
    if hist.empty:
        raise ValueError(f"yfinance returned empty price history for {ticker}.")
    df = hist.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df["trade_date"] = pd.to_datetime(df[date_col]).dt.date
    df["close"] = df["Close"].astype(float)
    return df[["trade_date", "close"]].sort_values("trade_date").reset_index(drop=True)


def _normalize_price_df(price_df: pd.DataFrame) -> pd.DataFrame:
    if "trade_date" not in price_df.columns or "close" not in price_df.columns:
        raise ValueError("price_df must contain 'trade_date' and 'close' columns.")
    df = price_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    return df.sort_values("trade_date").reset_index(drop=True)


def _find_first_on_or_after(df: pd.DataFrame, target: date) -> tuple[date, float] | None:
    sub = df[df["trade_date"] >= target]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return row["trade_date"], float(row["close"])


def _compute_window_return(
    df: pd.DataFrame, start_date: date, horizon_days: int
) -> float | None:
    start_hit = _find_first_on_or_after(df, start_date)
    end_hit = _find_first_on_or_after(df, start_date + timedelta(days=horizon_days))
    if start_hit is None or end_hit is None or start_hit[1] <= 0:
        return None
    return (end_hit[1] / start_hit[1]) - 1.0


def align_market_prices(
    price_df: pd.DataFrame,
    *,
    filing_date: date,
    diluted_shares: float,
    net_debt: float,
    sector_etf: str = "SPY",
    etf_price_df: pd.DataFrame | None = None,
    treasury_10y_df: pd.DataFrame | None = None,
    fallback_risk_free_rate: float = 0.0425,
) -> tuple[MarketAnchor, MacroRateContext, MarketGroundTruth]:
    """Split daily market series into strict Point-in-Time Anchor/Macro and post-filing GroundTruth.

    - MarketAnchor & MacroRateContext strictly use trade_date <= filing_date.
    - MarketGroundTruth consensus uses the first trading day strictly > filing_date.
    - 6M / 12M stock, sector ETF, and sector-neutral excess returns remain None if unlanded.
    """
    df = _normalize_price_df(price_df)

    # STRICT ANTI-LOOKAHEAD: MarketAnchor only sees dates <= filing_date
    pre_or_on = df[df["trade_date"] <= filing_date]
    if pre_or_on.empty:
        raise ValueError(f"No trading price found on or before filing_date {filing_date}.")
    anchor_row = pre_or_on.iloc[-1]
    anchor_date: date = anchor_row["trade_date"]
    anchor_price = float(anchor_row["close"])
    anchor_mcap = anchor_price * diluted_shares
    anchor_ev = anchor_mcap + net_debt

    market_anchor = MarketAnchor(
        price_date=anchor_date,
        share_price=anchor_price,
        market_cap=anchor_mcap,
        enterprise_value=anchor_ev,
    )

    # STRICT ANTI-LOOKAHEAD: Macro 10Y risk-free rate only sees dates <= filing_date
    if treasury_10y_df is not None and not treasury_10y_df.empty:
        tnx = _normalize_price_df(treasury_10y_df)
        tnx_pre = tnx[tnx["trade_date"] <= filing_date]
        if tnx_pre.empty:
            raise ValueError(f"No 10Y Treasury rate found on or before {filing_date}.")
        tnx_row = tnx_pre.iloc[-1]
        raw_yield = float(tnx_row["close"])
        # Yahoo Finance ^TNX quotes yields in percentage points (e.g. 4.25 -> 0.0425)
        rf_rate = raw_yield / 100.0 if raw_yield > 0.25 else raw_yield
        macro_context = MacroRateContext(
            rate_date=tnx_row["trade_date"],
            risk_free_rate_10y=rf_rate,
            source="^TNX",
        )
    else:
        macro_context = MacroRateContext(
            rate_date=anchor_date,
            risk_free_rate_10y=fallback_risk_free_rate,
            source="fallback_constant",
        )

    # Post-filing GroundTruth: strictly > filing_date (Optional for newest post_cutoff samples)
    post = df[df["trade_date"] > filing_date]
    if post.empty:
        return market_anchor, macro_context, MarketGroundTruth(sector_etf=sector_etf)

    cons_row = post.iloc[0]
    cons_date: date = cons_row["trade_date"]
    cons_price = float(cons_row["close"])
    cons_mcap = cons_price * diluted_shares
    cons_ev = cons_mcap + net_debt

    fwd_6m = _compute_window_return(df, cons_date, 182)
    fwd_12m = _compute_window_return(df, cons_date, 365)

    etf_6m: float | None = None
    etf_12m: float | None = None
    if etf_price_df is not None and not etf_price_df.empty:
        etf_norm = _normalize_price_df(etf_price_df)
        etf_6m = _compute_window_return(etf_norm, cons_date, 182)
        etf_12m = _compute_window_return(etf_norm, cons_date, 365)

    excess_6m = (fwd_6m - etf_6m) if (fwd_6m is not None and etf_6m is not None) else None
    excess_12m = (fwd_12m - etf_12m) if (fwd_12m is not None and etf_12m is not None) else None

    market_truth = MarketGroundTruth(
        consensus_date=cons_date,
        consensus_market_cap=cons_mcap,
        consensus_enterprise_value=cons_ev,
        sector_etf=sector_etf,
        forward_6m_return=fwd_6m,
        sector_etf_6m_return=etf_6m,
        excess_6m_return=excess_6m,
        forward_12m_return=fwd_12m,
        sector_etf_12m_return=etf_12m,
        excess_12m_return=excess_12m,
    )
    return market_anchor, macro_context, market_truth
