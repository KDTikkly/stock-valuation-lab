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

# 1. Per-share & share-count redaction patterns (MUST run strictly BEFORE total-dollar scaling)
_PER_SHARE_PHRASE_RE = re.compile(
    r"\$\s*\(?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*\)?\s*"
    r"per\s+(?:diluted\s+|basic\s+|common\s+)?shares?\b",
    flags=re.IGNORECASE,
)
_EPS_PHRASE_RE = re.compile(
    r"\b(?:diluted\s+|basic\s+)?(?:EPS|earnings\s+per\s+(?:diluted\s+|basic\s+)?share)\s+"
    r"(?:of\s+|was\s+|were\s+|reached\s+|at\s+)?\$\s*\(?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*\)?",
    flags=re.IGNORECASE,
)
_SHARE_COUNT_RE = re.compile(
    r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:trillion|billion|million|thousand|B|M|K)?\s+"
    r"(?:weighted[\s-]average\s+)?(?:diluted\s+|basic\s+|common\s+)?shares"
    r"(?:\s+outstanding)?\b",
    flags=re.IGNORECASE,
)

# 2. Total monetary amount patterns (scaled uniformly by k -> SCU)
_UNIT_GROUP = r"(trillion|billion|million|thousand|T|B|M|K)?"
_NUM_GROUP = r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"

_ACCOUNTING_NEG_DOLLAR_RE = re.compile(
    rf"\$\s*\(\s*{_NUM_GROUP}\s*\)\s*{_UNIT_GROUP}\b", flags=re.IGNORECASE
)
_DOLLAR_RANGE_RE = re.compile(
    rf"\$\s*{_NUM_GROUP}\s*(?:to|-|–|—)\s*\$\s*{_NUM_GROUP}\s*{_UNIT_GROUP}\b",
    flags=re.IGNORECASE,
)
_DOLLAR_AMOUNT_RE = re.compile(
    rf"\$\s*{_NUM_GROUP}\s*{_UNIT_GROUP}\b", flags=re.IGNORECASE
)
_USD_AMOUNT_RE = re.compile(
    rf"\bUSD\s*{_NUM_GROUP}\s*{_UNIT_GROUP}\b", flags=re.IGNORECASE
)
_WRITTEN_DOLLARS_RE = re.compile(
    rf"\b{_NUM_GROUP}\s*(trillion|billion|million|thousand)\s+(?:U\.?S\.?\s+)?dollars?\b",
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


def _format_scaled_num(raw_str: str, scale_factor: float) -> str:
    raw_num = float(raw_str.replace(",", ""))
    scaled = raw_num * scale_factor
    return f"{scaled:,.1f}" if "." in raw_str or scaled < 100 else f"{scaled:,.0f}"


def _redact_per_share_and_share_counts(text: str) -> str:
    """Hard-redact per-share dollar metrics and share counts BEFORE total-dollar scaling."""
    out = _EPS_PHRASE_RE.sub("[REDACTED PER-SHARE]", text)
    out = _PER_SHARE_PHRASE_RE.sub("[REDACTED PER-SHARE]", out)
    out = _SHARE_COUNT_RE.sub("[REDACTED SHARE COUNT]", out)
    return out


def _scale_dollar_amounts(text: str, scale_factor: float) -> str:
    """Scale all total monetary amounts in prose by scale_factor into SCU."""

    def _repl_neg(match: re.Match[str]) -> str:
        formatted = _format_scaled_num(match.group(1), scale_factor)
        unit = match.group(2) or ""
        suffix = f" {unit}" if unit else ""
        return f"SCU (-{formatted}){suffix}"

    def _repl_range(match: re.Match[str]) -> str:
        fmt1 = _format_scaled_num(match.group(1), scale_factor)
        fmt2 = _format_scaled_num(match.group(2), scale_factor)
        unit = match.group(3) or ""
        suffix = f" {unit}" if unit else ""
        return f"SCU {fmt1} to SCU {fmt2}{suffix}"

    def _repl_single(match: re.Match[str]) -> str:
        formatted = _format_scaled_num(match.group(1), scale_factor)
        unit = match.group(2) or ""
        suffix = f" {unit}" if unit else ""
        return f"SCU {formatted}{suffix}"

    out = _ACCOUNTING_NEG_DOLLAR_RE.sub(_repl_neg, text)
    out = _DOLLAR_RANGE_RE.sub(_repl_range, out)
    out = _DOLLAR_AMOUNT_RE.sub(_repl_single, out)
    out = _USD_AMOUNT_RE.sub(_repl_single, out)
    out = _WRITTEN_DOLLARS_RE.sub(_repl_single, out)
    return out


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
    """Strip entities/brands/executives/geo/years, redact per-share/shares, & scale total $."""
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

    # 7. STRICT ORDER: Hard-redact per-share dollar figures & share counts BEFORE total $ scaling
    out = _redact_per_share_and_share_counts(out)

    # 8. Scale all remaining total monetary figures in prose by scale_factor -> SCU
    out = _scale_dollar_amounts(out, scale_factor)

    # 9. Shift calendar years to relative T-2 / T-1 / T labels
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
