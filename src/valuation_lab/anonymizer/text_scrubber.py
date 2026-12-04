"""Stage 1 deterministic rule-based text scrubber for concise 10-K Business & MD&A excerpts."""

from __future__ import annotations

import re

from valuation_lab.schemas.anonymization import AnonymizedFilingText
from valuation_lab.schemas.financials import CompanyIdentity, FilingTextExcerpt

_CORPORATE_SUFFIXES = (
    "Corporation",
    "Incorporated",
    "Company",
    "Corp.",
    "Corp",
    "Inc.",
    "Inc",
    "Co.",
    "Ltd.",
    "Ltd",
    "LLC",
    "PLC",
)

_DOLLAR_AMOUNT_RE = re.compile(
    r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(trillion|billion|million|thousand|T|B|M|K)?\b",
    flags=re.IGNORECASE,
)


def _company_name_variants(name: str) -> list[str]:
    variants = {name.strip()}
    cleaned = name.strip()
    if cleaned.lower().startswith("the "):
        cleaned = cleaned[4:].strip()
        variants.add(cleaned)
    for suffix in _CORPORATE_SUFFIXES:
        pattern = re.compile(rf",?\s*\b{re.escape(suffix)}\s*$", flags=re.IGNORECASE)
        stripped = pattern.sub("", cleaned).strip(" ,")
        if len(stripped) >= 3:
            variants.add(stripped)
    return sorted(variants, key=len, reverse=True)


def _scale_dollar_amounts(text: str, scale_factor: float) -> str:
    def _replace(match: re.Match[str]) -> str:
        raw_num = float(match.group(1).replace(",", ""))
        unit = match.group(2) or ""
        scaled = raw_num * scale_factor
        formatted = f"{scaled:,.1f}" if "." in match.group(1) or scaled < 100 else f"{scaled:,.0f}"
        suffix = f" {unit}" if unit else ""
        return f"SCU {formatted}{suffix}"

    return _DOLLAR_AMOUNT_RE.sub(_replace, text)


def _shift_years(text: str, fiscal_years: list[int]) -> str:
    ordered = sorted(set(fiscal_years))
    n = len(ordered)
    result = text
    for idx, fy in enumerate(ordered):
        offset = (n - 1) - idx
        label = "Year T" if offset == 0 else f"Year T-{offset}"
        result = re.sub(rf"\bfiscal\s+{fy}\b", label, result, flags=re.IGNORECASE)
        result = re.sub(rf"\b{fy}\b", label, result)
    # Catch any remaining 4-digit calendar years (1990-2039)
    result = re.sub(r"\b(199\d|20[0-3]\d)\b", "[YEAR]", result)
    return result


def scrub_text_block(
    text: str,
    *,
    company: CompanyIdentity,
    fiscal_years: list[int],
    scale_factor: float,
) -> str:
    """Strip company name, ticker, CIK, brands, executives, geo terms, years, and raw $ amounts."""
    out = text

    # 1. Remove parenthetical ticker references like (NVDA)
    out = re.sub(rf"\(\s*{re.escape(company.ticker)}\s*\)", "", out, flags=re.IGNORECASE)

    # 2. Replace company name variants (longest first)
    for variant in _company_name_variants(company.name):
        out = re.sub(re.escape(variant), "[THE COMPANY]", out, flags=re.IGNORECASE)

    # 3. Replace standalone ticker & CIK
    out = re.sub(rf"\b{re.escape(company.ticker)}\b", "[THE COMPANY]", out, flags=re.IGNORECASE)
    out = re.sub(re.escape(company.cik), "[CIK]", out)
    cik_trimmed = company.cik.lstrip("0")
    if cik_trimmed:
        out = re.sub(re.escape(cik_trimmed), "[CIK]", out)

    # 4. Replace executive full names & distinctive surnames
    exec_tokens: list[str] = []
    for full_name in company.executive_terms:
        cleaned = full_name.strip()
        if cleaned:
            exec_tokens.append(cleaned)
            parts = cleaned.split()
            if len(parts) >= 2 and len(parts[-1]) >= 4:
                exec_tokens.append(parts[-1])
    for term in sorted(set(exec_tokens), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(term)}\b", "[EXECUTIVE]", out, flags=re.IGNORECASE)

    # 5. Replace geographic / HQ fingerprints
    for geo in sorted(company.geo_terms, key=len, reverse=True):
        if geo.strip():
            out = re.sub(rf"\b{re.escape(geo.strip())}\b", "[REGION]", out, flags=re.IGNORECASE)

    # 6. Replace brand / product proprietary terms (longest first)
    for term in sorted(company.brand_terms, key=len, reverse=True):
        if term.strip():
            out = re.sub(
                rf"\b{re.escape(term.strip())}\b",
                "[CORE OFFERING]",
                out,
                flags=re.IGNORECASE,
            )

    # 7. Scale explicit dollar figures in prose and replace currency symbol
    out = _scale_dollar_amounts(out, scale_factor)

    # 8. Shift calendar years to relative T-2 / T-1 / T labels
    out = _shift_years(out, fiscal_years)

    # Clean redundant whitespace
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def scrub_filing_text(
    filing_text: FilingTextExcerpt,
    *,
    company: CompanyIdentity,
    fiscal_years: list[int],
    scale_factor: float,
) -> AnonymizedFilingText:
    """Scrub both Business Summary (Item 1) and MD&A Summary (Item 7)."""
    return AnonymizedFilingText(
        business_summary=scrub_text_block(
            filing_text.business_summary,
            company=company,
            fiscal_years=fiscal_years,
            scale_factor=scale_factor,
        ),
        mda_summary=scrub_text_block(
            filing_text.mda_summary,
            company=company,
            fiscal_years=fiscal_years,
            scale_factor=scale_factor,
        ),
    )
