"""Strict Point-in-Time SEC EDGAR XBRL CompanyFacts parser using declarative tag priorities."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import yaml

from valuation_lab.schemas.financials import (
    FieldProvenance,
    FiscalYearRecord,
    FundamentalGroundTruth,
)

SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ANNUAL_FORMS = {"10-K", "10-K/A"}


def load_xbrl_tag_map(path: str | Path) -> dict[str, Any]:
    """Load declarative US-GAAP XBRL tag priority mapping from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_companyfacts(
    cik: str, user_agent: str = "stock-valuation-lab research@example.com"
) -> dict[str, Any]:
    """Fetch SEC EDGAR CompanyFacts JSON for a 10-digit CIK."""
    cik_padded = cik.zfill(10)
    url = SEC_COMPANYFACTS_URL.format(cik=cik_padded)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    return date.fromisoformat(raw[:10])


def _is_annual_duration(start_dt: date | None, end_dt: date | None) -> bool:
    if start_dt is None or end_dt is None:
        return False
    days = (end_dt - start_dt).days
    return 330 <= days <= 385


def _select_fact_for_year(
    us_gaap: dict[str, Any],
    *,
    tags: list[str],
    unit: str,
    target_fy: int,
    as_of_filing_date: date | None,
    min_filed_date: date | None = None,
    is_duration: bool,
) -> tuple[float, FieldProvenance] | None:
    """Select the highest-priority XBRL fact for a fiscal year within filing date bounds."""
    for tag in tags:
        tag_obj = us_gaap.get(tag)
        if not tag_obj:
            continue
        unit_entries = tag_obj.get("units", {}).get(unit, [])
        candidates: list[dict[str, Any]] = []
        for entry in unit_entries:
            if entry.get("form") not in ANNUAL_FORMS:
                continue
            filed_dt = _parse_iso_date(entry.get("filed"))
            end_dt = _parse_iso_date(entry.get("end"))
            start_dt = _parse_iso_date(entry.get("start"))
            if filed_dt is None or end_dt is None:
                continue
            # STRICT ANTI-LOOKAHEAD GUARD: never use facts filed after as_of_filing_date
            if as_of_filing_date is not None and filed_dt > as_of_filing_date:
                continue
            if min_filed_date is not None and filed_dt <= min_filed_date:
                continue
            if end_dt.year != target_fy:
                continue
            if is_duration and not _is_annual_duration(start_dt, end_dt):
                continue
            val = entry.get("val")
            if val is None:
                continue
            candidates.append(
                {
                    "val": float(val),
                    "filed": filed_dt,
                    "end": end_dt,
                    "tag": tag,
                    "unit": unit,
                }
            )
        if candidates:
            best = max(candidates, key=lambda c: (c["filed"], c["end"]))
            prov = FieldProvenance(
                field_name="",
                xbrl_tag=best["tag"],
                fiscal_year=target_fy,
                period_end=best["end"],
                filed_date=best["filed"],
                unit=best["unit"],
            )
            return best["val"], prov
    return None


def extract_point_in_time_financials(
    companyfacts: dict[str, Any],
    *,
    target_fiscal_years: list[int],
    as_of_filing_date: date,
    tag_map: dict[str, Any],
) -> tuple[list[FiscalYearRecord], list[FieldProvenance]]:
    """Extract canonical annual FiscalYearRecords strictly as of as_of_filing_date.

    Raises ValueError if any required canonical field is missing under the Point-in-Time constraint
    (no fallback to non-SEC sources).
    """
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    duration_spec: dict[str, Any] = tag_map.get("duration_fields", {})
    instant_spec: dict[str, Any] = tag_map.get("instant_fields", {})

    records: list[FiscalYearRecord] = []
    provenance_list: list[FieldProvenance] = []

    for fy in sorted(target_fiscal_years):
        extracted: dict[str, float] = {}
        period_end: date | None = None

        for field_name, spec in duration_spec.items():
            res = _select_fact_for_year(
                us_gaap,
                tags=spec["tags"],
                unit=spec["unit"],
                target_fy=fy,
                as_of_filing_date=as_of_filing_date,
                is_duration=True,
            )
            if res is None:
                if spec.get("optional", False):
                    extracted[field_name] = 0.0
                    continue
                raise ValueError(
                    f"Missing required duration field '{field_name}' for FY{fy} "
                    f"as of {as_of_filing_date}."
                )
            val, prov = res
            prov.field_name = field_name
            extracted[field_name] = abs(val) if field_name == "capex" else val
            provenance_list.append(prov)
            if field_name == "revenue":
                period_end = prov.period_end

        for field_name, spec in instant_spec.items():
            res = _select_fact_for_year(
                us_gaap,
                tags=spec["tags"],
                unit=spec["unit"],
                target_fy=fy,
                as_of_filing_date=as_of_filing_date,
                is_duration=False,
            )
            if res is None:
                if spec.get("optional", False):
                    extracted[field_name] = 0.0
                    continue
                raise ValueError(
                    f"Missing required instant field '{field_name}' for FY{fy} "
                    f"as of {as_of_filing_date}."
                )
            val, prov = res
            prov.field_name = field_name
            extracted[field_name] = (
                max(0.0, val) if "debt" in field_name or "cash" in field_name else val
            )
            provenance_list.append(prov)

        total_debt = extracted.get("long_term_debt", 0.0) + extracted.get("short_term_debt", 0.0)
        assert period_end is not None

        records.append(
            FiscalYearRecord(
                fiscal_year=fy,
                period_end=period_end,
                revenue=extracted["revenue"],
                operating_income=extracted["operating_income"],
                net_income=extracted["net_income"],
                operating_cash_flow=extracted["operating_cash_flow"],
                capex=extracted["capex"],
                cash_and_equivalents=extracted["cash_and_equivalents"],
                short_term_investments=extracted.get("short_term_investments", 0.0),
                total_debt=total_debt,
                diluted_shares=extracted["diluted_shares"],
            )
        )

    return records, provenance_list


def extract_t1_fundamental_ground_truth(
    companyfacts: dict[str, Any],
    *,
    base_fy: int,
    base_filing_date: date,
    base_revenue: float,
    tag_map: dict[str, Any],
) -> FundamentalGroundTruth:
    """Extract realized T+1 fundamental drivers strictly into isolated GroundTruth.

    Returns an all-None FundamentalGroundTruth if T+1 10-K is not yet filed (e.g., post_cutoff).
    """
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    duration_spec: dict[str, Any] = tag_map.get("duration_fields", {})
    t1_fy = base_fy + 1

    rev_res = _select_fact_for_year(
        us_gaap,
        tags=duration_spec["revenue"]["tags"],
        unit=duration_spec["revenue"]["unit"],
        target_fy=t1_fy,
        as_of_filing_date=None,
        min_filed_date=base_filing_date,
        is_duration=True,
    )
    if rev_res is None:
        return FundamentalGroundTruth()

    t1_rev, rev_prov = rev_res
    op_res = _select_fact_for_year(
        us_gaap,
        tags=duration_spec["operating_income"]["tags"],
        unit=duration_spec["operating_income"]["unit"],
        target_fy=t1_fy,
        as_of_filing_date=None,
        min_filed_date=base_filing_date,
        is_duration=True,
    )
    ocf_res = _select_fact_for_year(
        us_gaap,
        tags=duration_spec["operating_cash_flow"]["tags"],
        unit=duration_spec["operating_cash_flow"]["unit"],
        target_fy=t1_fy,
        as_of_filing_date=None,
        min_filed_date=base_filing_date,
        is_duration=True,
    )
    capex_res = _select_fact_for_year(
        us_gaap,
        tags=duration_spec["capex"]["tags"],
        unit=duration_spec["capex"]["unit"],
        target_fy=t1_fy,
        as_of_filing_date=None,
        min_filed_date=base_filing_date,
        is_duration=True,
    )

    t1_rev_growth = (t1_rev / base_revenue) - 1.0 if base_revenue > 0 else None
    t1_op_margin = (op_res[0] / t1_rev) if (op_res is not None and t1_rev > 0) else None

    t1_fcf_conv: float | None = None
    if op_res is not None and ocf_res is not None and capex_res is not None:
        t1_ebit = op_res[0]
        t1_fcf = ocf_res[0] - abs(capex_res[0])
        if t1_ebit > 0:
            t1_fcf_conv = t1_fcf / t1_ebit

    return FundamentalGroundTruth(
        t1_fiscal_year=t1_fy,
        t1_filing_date=rev_prov.filed_date,
        t1_revenue_growth=t1_rev_growth,
        t1_operating_margin=t1_op_margin,
        t1_fcf_conversion=t1_fcf_conv,
    )
