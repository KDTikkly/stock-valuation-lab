"""Local JSON & Parquet persistence and temporal split tagging for Point-in-Time snapshots."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from valuation_lab.schemas.financials import PointInTimeSnapshot, TemporalSplit


def assign_temporal_split(filing_date: date, knowledge_cutoff_date: date) -> TemporalSplit:
    """Assign 'in_cutoff' if filing_date <= knowledge_cutoff_date else 'post_cutoff'."""
    return "in_cutoff" if filing_date <= knowledge_cutoff_date else "post_cutoff"


def save_snapshot(snapshot: PointInTimeSnapshot, out_dir: str | Path) -> Path:
    """Persist a PointInTimeSnapshot to JSON in out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{snapshot.snapshot_id}.json"
    path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_snapshot(path: str | Path) -> PointInTimeSnapshot:
    """Load and validate a PointInTimeSnapshot from JSON."""
    raw = Path(path).read_text(encoding="utf-8")
    return PointInTimeSnapshot.model_validate_json(raw)


def load_snapshots_from_dir(directory: str | Path) -> list[PointInTimeSnapshot]:
    """Load all validated JSON snapshots from a directory, sorted by snapshot_id."""
    dir_path = Path(directory)
    snapshots = [load_snapshot(p) for p in sorted(dir_path.glob("*.json"))]
    return sorted(snapshots, key=lambda s: s.snapshot_id)


def save_snapshots_parquet_index(
    snapshots: list[PointInTimeSnapshot], out_path: str | Path
) -> Path:
    """Write a flat Parquet index summarizing cached Point-in-Time snapshots."""
    rows = []
    for snap in snapshots:
        latest = snap.model_input.latest
        ft = snap.ground_truth.fundamental_truth
        mt = snap.ground_truth.market_truth
        rows.append(
            {
                "snapshot_id": snap.snapshot_id,
                "ticker": snap.company.ticker,
                "cik": snap.company.cik,
                "sector": snap.company.sector,
                "sector_etf": snap.company.sector_etf,
                "fiscal_year": snap.fiscal_year,
                "filing_date": snap.filing_date.isoformat(),
                "temporal_split": snap.temporal_split,
                "revenue": latest.revenue,
                "operating_income": latest.operating_income,
                "free_cash_flow": latest.free_cash_flow,
                "net_debt": latest.net_debt,
                "risk_free_rate_10y": snap.model_input.macro_context.risk_free_rate_10y,
                "anchor_market_cap": snap.model_input.market_anchor.market_cap,
                "consensus_market_cap": mt.consensus_market_cap,
                "t1_revenue_growth": ft.t1_revenue_growth,
                "t1_operating_margin": ft.t1_operating_margin,
                "t1_fcf_conversion": ft.t1_fcf_conversion,
                "excess_6m_return": mt.excess_6m_return,
                "excess_12m_return": mt.excess_12m_return,
            }
        )
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path
