"""Point-in-Time SEC EDGAR XBRL parser, yfinance price/ETF aligner, and local snapshot cache."""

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
    load_snapshots_from_dir,
    save_snapshot,
    save_snapshots_parquet_index,
)

__all__ = [
    "align_market_prices",
    "assign_temporal_split",
    "extract_point_in_time_financials",
    "extract_t1_fundamental_ground_truth",
    "fetch_companyfacts",
    "fetch_yfinance_history",
    "load_snapshot",
    "load_snapshots_from_dir",
    "load_xbrl_tag_map",
    "save_snapshot",
    "save_snapshots_parquet_index",
]
