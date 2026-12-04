"""Milestone 1 MANDATORY anti-lookahead unit tests (strict filing_date & GroundTruth isolation)."""

from __future__ import annotations

import copy
import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from valuation_lab.data.market_data import align_market_prices
from valuation_lab.data.sec_edgar import (
    extract_point_in_time_financials,
    extract_t1_fundamental_ground_truth,
    load_xbrl_tag_map,
)
from valuation_lab.data.snapshot_store import assign_temporal_split, load_snapshots_from_dir
from valuation_lab.schemas.financials import (
    MAX_EXCERPT_CHARS,
    FilingTextExcerpt,
    PointInTimeSnapshot,
)


def _make_synthetic_companyfacts(
    *, include_future_restatement: bool, include_t1_filing: bool = False
) -> dict:
    """Build a minimal SEC EDGAR CompanyFacts payload with optional future facts & T+1 10-K."""
    rev_entries = [
        {
            "form": "10-K",
            "start": "2022-01-01",
            "end": "2022-12-31",
            "filed": "2023-02-15",
            "val": 100_000_000.0,
        },
        {
            "form": "10-K",
            "start": "2023-01-01",
            "end": "2023-12-31",
            "filed": "2024-02-15",
            "val": 115_000_000.0,
        },
    ]
    if include_future_restatement:
        rev_entries.append(
            {
                "form": "10-K/A",
                "start": "2023-01-01",
                "end": "2023-12-31",
                "filed": "2024-02-25",
                "val": 999_999_999.0,
            }
        )

    def _dur(v22: float, v23: float, v24: float | None = None) -> dict:
        entries = [
            {
                "form": "10-K",
                "start": "2022-01-01",
                "end": "2022-12-31",
                "filed": "2023-02-15",
                "val": v22,
            },
            {
                "form": "10-K",
                "start": "2023-01-01",
                "end": "2023-12-31",
                "filed": "2024-02-15",
                "val": v23,
            },
        ]
        if include_t1_filing and v24 is not None:
            entries.append(
                {
                    "form": "10-K",
                    "start": "2024-01-01",
                    "end": "2024-12-31",
                    "filed": "2025-02-14",
                    "val": v24,
                }
            )
        return {"units": {"USD": entries}}

    if include_t1_filing:
        rev_entries.append(
            {
                "form": "10-K",
                "start": "2024-01-01",
                "end": "2024-12-31",
                "filed": "2025-02-14",
                "val": 138_000_000.0,  # +20% vs 115M
            }
        )

    def _inst(unit: str, v22: float, v23: float) -> dict:
        return {
            "units": {
                unit: [
                    {"form": "10-K", "end": "2022-12-31", "filed": "2023-02-15", "val": v22},
                    {"form": "10-K", "end": "2023-12-31", "filed": "2024-02-15", "val": v23},
                ]
            }
        }

    return {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": rev_entries}},
                "OperatingIncomeLoss": _dur(20_000_000.0, 24_000_000.0, 34_500_000.0),
                "NetIncomeLoss": _dur(15_000_000.0, 18_000_000.0, 25_000_000.0),
                "NetCashProvidedByUsedInOperatingActivities": _dur(
                    22_000_000.0, 26_000_000.0, 33_000_000.0
                ),
                "PaymentsToAcquirePropertyPlantAndEquipment": _dur(
                    4_000_000.0, 5_000_000.0, 5_400_000.0
                ),
                "CashAndCashEquivalentsAtCarryingValue": _inst("USD", 10_000_000.0, 12_000_000.0),
                "LongTermDebtNoncurrent": _inst("USD", 30_000_000.0, 28_000_000.0),
                "WeightedAverageNumberOfDilutedSharesOutstanding": _inst(
                    "shares", 1_000_000.0, 1_000_000.0
                ),
            }
        }
    }


def test_sec_edgar_parser_excludes_future_facts_and_isolates_t1_truth() -> None:
    """Future restatements & T+1 10-Ks must not alter ModelInput; T+1 goes strictly to Truth."""
    tag_map = load_xbrl_tag_map("configs/xbrl_tag_map.yaml")
    as_of = date(2024, 2, 15)

    clean_payload = _make_synthetic_companyfacts(
        include_future_restatement=False, include_t1_filing=False
    )
    polluted_payload = _make_synthetic_companyfacts(
        include_future_restatement=True, include_t1_filing=True
    )

    rec_clean, prov_clean = extract_point_in_time_financials(
        clean_payload, target_fiscal_years=[2022, 2023], as_of_filing_date=as_of, tag_map=tag_map
    )
    rec_polluted, prov_polluted = extract_point_in_time_financials(
        polluted_payload, target_fiscal_years=[2022, 2023], as_of_filing_date=as_of, tag_map=tag_map
    )

    assert rec_polluted[-1].revenue == 115_000_000.0
    assert all(p.filed_date <= as_of for p in prov_polluted)

    hash_clean = hashlib.sha256(
        "".join(r.model_dump_json() for r in rec_clean).encode()
    ).hexdigest()
    hash_polluted = hashlib.sha256(
        "".join(r.model_dump_json() for r in rec_polluted).encode()
    ).hexdigest()
    assert hash_clean == hash_polluted
    assert len(prov_clean) == len(prov_polluted)

    # T+1 truth extraction: returns None fields when T+1 not filed, exact ratios when filed
    empty_t1 = extract_t1_fundamental_ground_truth(
        clean_payload,
        base_fy=2023,
        base_filing_date=as_of,
        base_revenue=115_000_000.0,
        tag_map=tag_map,
    )
    assert empty_t1.t1_revenue_growth is None
    assert empty_t1.t1_operating_margin is None
    assert empty_t1.t1_fcf_conversion is None

    realized_t1 = extract_t1_fundamental_ground_truth(
        polluted_payload,
        base_fy=2023,
        base_filing_date=as_of,
        base_revenue=115_000_000.0,
        tag_map=tag_map,
    )
    assert realized_t1.t1_fiscal_year == 2024
    assert realized_t1.t1_filing_date == date(2025, 2, 14)
    assert realized_t1.t1_revenue_growth is not None
    assert abs(realized_t1.t1_revenue_growth - 0.20) < 1e-9
    assert realized_t1.t1_operating_margin is not None
    assert abs(realized_t1.t1_operating_margin - 0.25) < 1e-9
    # FCF = 33.0M - 5.4M = 27.6M; EBIT = 34.5M -> 27.6 / 34.5 = 0.80
    assert realized_t1.t1_fcf_conversion is not None
    assert abs(realized_t1.t1_fcf_conversion - 0.80) < 1e-9


def test_market_price_etf_and_treasury_alignment_enforces_no_lookahead() -> None:
    """Anchor & 10Y rate strictly use <= filing_date; ETF excess returns stay in GroundTruth."""
    filing_dt = date(2024, 2, 15)
    stock_df = pd.DataFrame(
        [
            {"trade_date": date(2024, 2, 14), "close": 100.0},
            {"trade_date": date(2024, 2, 15), "close": 102.0},
            {"trade_date": date(2024, 2, 16), "close": 110.0},  # consensus
            {"trade_date": date(2024, 8, 19), "close": 121.0},  # +10% stock 6M
            # Intentionally omit 12M date to verify Optional post_cutoff handling
        ]
    )
    etf_df = pd.DataFrame(
        [
            {"trade_date": date(2024, 2, 15), "close": 200.0},
            {"trade_date": date(2024, 2, 16), "close": 200.0},
            {"trade_date": date(2024, 8, 19), "close": 212.0},  # +6% ETF 6M -> +4% excess
        ]
    )
    tnx_df = pd.DataFrame(
        [
            {"trade_date": date(2024, 2, 15), "close": 4.24},
            {"trade_date": date(2024, 2, 16), "close": 5.99},  # future rate must be ignored
        ]
    )

    anchor, macro, market_gt = align_market_prices(
        stock_df,
        filing_date=filing_dt,
        diluted_shares=1_000_000.0,
        net_debt=16_000_000.0,
        sector_etf="XLK",
        etf_price_df=etf_df,
        treasury_10y_df=tnx_df,
    )

    assert anchor.price_date <= filing_dt
    assert anchor.share_price == 102.0
    assert macro.rate_date <= filing_dt
    assert abs(macro.risk_free_rate_10y - 0.0424) < 1e-9

    assert market_gt.consensus_date == date(2024, 2, 16)
    assert market_gt.excess_6m_return is not None
    assert abs(market_gt.excess_6m_return - 0.04) < 1e-9
    assert market_gt.forward_12m_return is None
    assert market_gt.excess_12m_return is None


def test_snapshot_schema_blocks_lookahead_and_enforces_excerpt_budget() -> None:
    """Pydantic schema must reject lookahead violations, bad temporal splits, and bloated texts."""
    snapshots = load_snapshots_from_dir(Path("data/fixtures"))
    base_data = snapshots[0].model_dump()

    # 1. Anchor price_date > filing_date must fail
    bad_anchor = copy.deepcopy(base_data)
    bad_anchor["model_input"]["market_anchor"]["price_date"] = "2023-11-06"
    with pytest.raises(ValidationError, match="Lookahead violation"):
        PointInTimeSnapshot.model_validate(bad_anchor)

    # 2. Macro rate_date > filing_date must fail
    bad_macro = copy.deepcopy(base_data)
    bad_macro["model_input"]["macro_context"]["rate_date"] = "2023-11-06"
    with pytest.raises(ValidationError, match="Lookahead violation"):
        PointInTimeSnapshot.model_validate(bad_macro)

    # 3. Provenance filed_date > filing_date must fail
    bad_prov = copy.deepcopy(base_data)
    bad_prov["model_input"]["provenance"][0]["filed_date"] = "2023-11-10"
    with pytest.raises(ValidationError, match="Lookahead violation"):
        PointInTimeSnapshot.model_validate(bad_prov)

    # 4. T+1 filing_date <= filing_date must fail
    bad_t1 = copy.deepcopy(base_data)
    bad_t1["ground_truth"]["fundamental_truth"]["t1_filing_date"] = "2023-11-03"
    with pytest.raises(ValidationError, match="t1_filing_date"):
        PointInTimeSnapshot.model_validate(bad_t1)

    # 5. Concise 10-K excerpt budget guardrail (~1.5k-3k tokens)
    with pytest.raises(ValidationError, match="budget"):
        FilingTextExcerpt(business_summary="x" * (MAX_EXCERPT_CHARS + 1), mda_summary="short")

    # 6. Temporal split helper & post_cutoff Optional ground truth fixture
    assert assign_temporal_split(date(2024, 2, 21), date(2024, 3, 1)) == "in_cutoff"
    assert assign_temporal_split(date(2025, 2, 26), date(2024, 3, 1)) == "post_cutoff"
    nvda_2025 = next(s for s in snapshots if s.snapshot_id == "NVDA_2025")
    assert nvda_2025.temporal_split == "post_cutoff"
    assert nvda_2025.ground_truth.fundamental_truth.t1_revenue_growth is None
    assert nvda_2025.ground_truth.market_truth.excess_12m_return is None
