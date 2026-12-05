"""SEC EDGAR 10-K HTML fetcher (rate-limited + cached) and TOC-skipping Item 1/7 extractor."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from valuation_lab.schemas.financials import MAX_EXCERPT_CHARS, FilingTextExcerpt

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_no_nodash}/{doc}"

# Regex patterns for 10-K section headers (Item 1, Item 1A/1B/2, Item 7, Item 7A/8)
_ITEM1_START_RE = re.compile(
    r"(?:^|\n)\s*item\s+1\b[\.\:\-\s]*(?:business\b)?", flags=re.IGNORECASE
)
_ITEM1_END_RE = re.compile(
    r"(?:^|\n)\s*item\s+(?:1a|1b|1c|2)\b[\.\:\-\s]*", flags=re.IGNORECASE
)
_ITEM7_START_RE = re.compile(
    r"(?:^|\n)\s*item\s+7\b[\.\:\-\s]*(?:management['’]?s\s+discussion\b)?",
    flags=re.IGNORECASE,
)
_ITEM7_END_RE = re.compile(
    r"(?:^|\n)\s*item\s+(?:7a|8)\b[\.\:\-\s]*", flags=re.IGNORECASE
)

_TOC_PAGE_NUM_RE = re.compile(r"^\s*[^\n]{0,120}(?:\.{2,}|\s{2,})\s*\d{1,4}\s*$")


class _RateLimiter:
    """Polite SEC EDGAR rate limiter (default <= 5 requests/sec, well under SEC 10 req/s cap)."""

    def __init__(self, min_interval_sec: float = 0.2) -> None:
        self.min_interval_sec = min_interval_sec
        self._last_ts: float = 0.0

    def wait(self) -> None:
        if self.min_interval_sec <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_ts = time.monotonic()


def _resolve_10k_document_meta(
    submissions: dict[str, Any], target_fiscal_year: int
) -> tuple[str, str, str] | None:
    """Find (accession_number, primary_document, filing_date) for a 10-K matching target FY."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    report_dates = recent.get("reportDate", [])
    filing_dates = recent.get("filingDate", [])
    accession_numbers = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    for form, rep_dt, fil_dt, acc, doc in zip(
        forms, report_dates, filing_dates, accession_numbers, primary_docs, strict=False
    ):
        if form != "10-K":
            continue
        rep_year = int(str(rep_dt)[:4]) if rep_dt and len(str(rep_dt)) >= 4 else None
        fil_year = int(str(fil_dt)[:4]) if fil_dt and len(str(fil_dt)) >= 4 else None
        # Fiscal year-end is typically target_fiscal_year (or Jan of target_fiscal_year for NVDA)
        if rep_year == target_fiscal_year or (
            rep_year is None and fil_year in {target_fiscal_year, target_fiscal_year + 1}
        ):
            return str(acc), str(doc), str(fil_dt)
    return None


def fetch_10k_primary_html(
    cik: str,
    fiscal_year: int,
    *,
    user_agent: str = "stock-valuation-lab research@example.com",
    cache_dir: str | Path = "data/snapshots/filings",
    min_interval_sec: float = 0.2,
    client: httpx.Client | None = None,
) -> str:
    """Fetch and locally cache the primary 10-K HTML document from SEC EDGAR."""
    cik_padded = cik.zfill(10)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"CIK{cik_padded}_FY{fiscal_year}_10K.html"

    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")

    limiter = _RateLimiter(min_interval_sec=min_interval_sec)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}

    owns_client = client is None
    http = client or httpx.Client(timeout=45.0, follow_redirects=True)
    try:
        limiter.wait()
        sub_url = SEC_SUBMISSIONS_URL.format(cik=cik_padded)
        sub_resp = http.get(sub_url, headers=headers)
        sub_resp.raise_for_status()
        submissions = sub_resp.json()

        meta = _resolve_10k_document_meta(submissions, fiscal_year)
        if meta is None:
            raise ValueError(
                f"Could not locate 10-K primary document for CIK {cik_padded} FY{fiscal_year}."
            )
        acc_no, primary_doc, _ = meta
        doc_url = SEC_ARCHIVES_DOC_URL.format(
            cik_int=int(cik_padded),
            acc_no_nodash=acc_no.replace("-", ""),
            doc=primary_doc,
        )
        limiter.wait()
        doc_resp = http.get(doc_url, headers=headers)
        doc_resp.raise_for_status()
        html = doc_resp.text
        cache_file.write_text(html, encoding="utf-8")
        return html
    finally:
        if owns_client:
            http.close()


def html_to_clean_text(html: str) -> str:
    """Strip HTML tags, scripts/styles, and large numeric tables into clean newline paragraphs."""
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript", "head", "ix:header"]):
        tag.decompose()

    # Remove large financial tables (tables with >= 4 rows) to keep narrative prose clean
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) >= 4:
            table.decompose()

    raw_text = soup.get_text(separator="\n")
    raw_text = raw_text.replace("\xa0", " ").replace("\u200b", "")

    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        if normalized:
            cleaned_lines.append(normalized)
    return "\n".join(cleaned_lines)


def _is_toc_match(text: str, match: re.Match[str]) -> bool:
    """Heuristic to skip Table of Contents lines (e.g. 'Item 1. Business .... 4')."""
    anchor = match.start() + 1 if text[match.start()] == "\n" else match.start()
    line_start = text.rfind("\n", 0, anchor) + 1
    line_end = text.find("\n", anchor)
    if line_end == -1:
        line_end = len(text)
    full_line = text[line_start:line_end].strip()

    if _TOC_PAGE_NUM_RE.match(full_line):
        return True
    # Check if the very next line is just a bare page number (common in HTML TOCs)
    next_end = text.find("\n", line_end + 1)
    if next_end == -1:
        next_end = len(text)
    next_line = text[line_end + 1 : next_end].strip()
    if re.fullmatch(r"\d{1,4}", next_line):
        return True
    return False


def _extract_section_body(
    text: str,
    start_re: re.Pattern[str],
    end_re: re.Pattern[str],
    *,
    min_section_chars: int = 200,
) -> str:
    """Extract the longest non-TOC narrative span between start_re and end_re."""
    best_span = ""
    for m_start in start_re.finditer(text):
        if _is_toc_match(text, m_start):
            continue
        search_from = m_start.end()
        m_end = None
        for cand_end in end_re.finditer(text, pos=search_from):
            if _is_toc_match(text, cand_end):
                continue
            if cand_end.start() - search_from >= min_section_chars:
                m_end = cand_end
                break
        slice_end = m_end.start() if m_end is not None else min(len(text), search_from + 40_000)
        candidate = text[m_start.start() : slice_end].strip()
        if len(candidate) > len(best_span):
            best_span = candidate
    return best_span


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim text cleanly at paragraph or sentence boundaries within ~4 chars/token budget."""
    max_chars = max(200, max_tokens * 4)
    if len(text) <= max_chars:
        return text.strip()

    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    selected: list[str] = []
    total = 0
    for para in paragraphs:
        added = len(para) + (1 if selected else 0)
        if total + added <= max_chars:
            selected.append(para)
            total += added
        else:
            if not selected:
                # Single very long paragraph: trim at last sentence boundary
                clipped = para[:max_chars]
                last_period = clipped.rfind(". ")
                if last_period > max_chars // 2:
                    clipped = clipped[: last_period + 1]
                selected.append(clipped.strip())
            break
    return "\n".join(selected).strip()


def extract_item1_and_item7(
    html: str,
    *,
    max_tokens_per_section: int = 1200,
) -> FilingTextExcerpt:
    """Extract concise Item 1 (Business) and Item 7 (MD&A) excerpts from 10-K HTML.

    Default budget: up to 1,200 tokens per section (~2,400 tokens total, well inside the
    v0.1/v0.2 1,500-3,000 token budget and MAX_EXCERPT_CHARS guardrail).
    """
    clean_text = html_to_clean_text(html)

    item1_raw = _extract_section_body(clean_text, _ITEM1_START_RE, _ITEM1_END_RE)
    item7_raw = _extract_section_body(clean_text, _ITEM7_START_RE, _ITEM7_END_RE)

    if not item1_raw:
        raise ValueError("Failed to locate Item 1 (Business) body in 10-K HTML.")
    if not item7_raw:
        raise ValueError("Failed to locate Item 7 (MD&A) body in 10-K HTML.")

    per_sec_cap = min(max_tokens_per_section, (MAX_EXCERPT_CHARS // 8))
    biz_summary = truncate_to_token_budget(item1_raw, max_tokens=per_sec_cap)
    mda_summary = truncate_to_token_budget(item7_raw, max_tokens=per_sec_cap)

    return FilingTextExcerpt(business_summary=biz_summary, mda_summary=mda_summary)


def fetch_and_extract_10k_excerpts(
    cik: str,
    fiscal_year: int,
    *,
    user_agent: str = "stock-valuation-lab research@example.com",
    cache_dir: str | Path = "data/snapshots/filings",
    max_tokens_per_section: int = 1200,
    min_interval_sec: float = 0.2,
    client: httpx.Client | None = None,
) -> FilingTextExcerpt:
    """Convenience end-to-end helper: fetch (cached) 10-K HTML and extract Item 1 & Item 7."""
    html = fetch_10k_primary_html(
        cik,
        fiscal_year,
        user_agent=user_agent,
        cache_dir=cache_dir,
        min_interval_sec=min_interval_sec,
        client=client,
    )
    return extract_item1_and_item7(html, max_tokens_per_section=max_tokens_per_section)
