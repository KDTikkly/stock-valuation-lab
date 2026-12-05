"""Milestone 2.1 mandatory unit tests for SEC 10-K HTML extraction, TOC skipping, and caching."""

from __future__ import annotations

from pathlib import Path

import httpx

from valuation_lab.data.filing_text import (
    extract_item1_and_item7,
    fetch_10k_primary_html,
    fetch_and_extract_10k_excerpts,
)


def _make_synthetic_10k_html(*, repeat_paragraphs: int = 1) -> str:
    """Build a realistic 10-K HTML with a Table of Contents, large numeric table, and real body."""
    biz_para = (
        "<p>We design and sell accelerated computing platforms and enterprise software globally "
        "to cloud service providers, data center operators, and industrial manufacturers.</p>"
    ) * repeat_paragraphs
    mda_para = (
        "<p>Revenue increased 125.9% to $60.9 billion in fiscal 2024 driven by surging demand "
        "for data center compute clusters, expanding operating margin to 54.1% and free cash flow "
        "to $27.0 billion.</p>"
    ) * repeat_paragraphs

    return f"""
    <html>
      <head><title>Form 10-K</title></head>
      <body>
        <h2>TABLE OF CONTENTS</h2>
        <p>Item 1. Business ................................................ 4</p>
        <p>Item 1A. Risk Factors ........................................... 15</p>
        <p>Item 7. Management's Discussion and Analysis .................... 32</p>
        <p>Item 7A. Quantitative and Qualitative Disclosures ............... 48</p>

        <h2>PART I</h2>
        <h3>ITEM 1. BUSINESS</h3>
        {biz_para}
        <table>
          <tr><td>Year</td><td>Revenue</td></tr>
          <tr><td>2022</td><td>26914</td></tr>
          <tr><td>2023</td><td>26974</td></tr>
          <tr><td>2024</td><td>60922</td></tr>
        </table>
        <p>Our engineering organization focuses on full-stack hardware-software co-design and
        long-term ecosystem partnerships across enterprise verticals.</p>

        <h3>ITEM 1A. RISK FACTORS</h3>
        <p>Supply chain concentration and export controls could adversely impact shipments.</p>

        <h2>PART II</h2>
        <h3>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION</h3>
        {mda_para}
        <p>Capital expenditures remained disciplined while operating cash flow conversion stayed
        above historical averages throughout the fiscal year.</p>

        <h3>ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK</h3>
        <p>We are exposed to foreign currency and interest rate fluctuations.</p>
      </body>
    </html>
    """


def test_extract_item1_and_item7_skips_toc_and_respects_token_budget() -> None:
    """Extractor must skip TOC entries, drop large tables, and keep total tokens <= 3,000."""
    html = _make_synthetic_10k_html(repeat_paragraphs=40)
    excerpt = extract_item1_and_item7(html, max_tokens_per_section=1200)

    # Confirm TOC lines were skipped and actual narrative body was captured
    assert "...." not in excerpt.business_summary
    assert "...." not in excerpt.mda_summary
    assert "accelerated computing platforms" in excerpt.business_summary
    assert "Revenue increased 125.9%" in excerpt.mda_summary

    # Confirm Item 1A / Item 7A boundaries were respected
    assert "Supply chain concentration" not in excerpt.business_summary
    assert "foreign currency and interest rate fluctuations" not in excerpt.mda_summary

    # Confirm large numeric table was stripped
    assert "26914" not in excerpt.business_summary

    # Confirm concise token budget (<= 3,000 tokens total)
    assert excerpt.approx_tokens <= 3000


def test_fetch_10k_primary_html_uses_local_cache_without_repeat_http(tmp_path: Path) -> None:
    """Second fetch for the same (cik, fiscal_year) must hit local cache with zero HTTP calls."""
    html_body = _make_synthetic_10k_html(repeat_paragraphs=3)
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert "User-Agent" in request.headers
        if "submissions/CIK0001045810.json" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "filings": {
                        "recent": {
                            "form": ["10-Q", "10-K"],
                            "reportDate": ["2024-04-28", "2024-01-28"],
                            "filingDate": ["2024-05-29", "2024-02-21"],
                            "accessionNumber": ["0001045810-24-000099", "0001045810-24-000029"],
                            "primaryDocument": ["q1.htm", "nvda-20240128.htm"],
                        }
                    }
                },
            )
        if "nvda-20240128.htm" in str(request.url):
            return httpx.Response(200, text=html_body)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        html1 = fetch_10k_primary_html(
            "0001045810",
            2024,
            user_agent="test-agent research@example.com",
            cache_dir=tmp_path,
            min_interval_sec=0.0,
            client=client,
        )
        assert len(calls) == 2  # submissions JSON + primary 10-K HTML

        # Second call MUST hit disk cache without making any HTTP request
        excerpt2 = fetch_and_extract_10k_excerpts(
            "0001045810",
            2024,
            user_agent="test-agent research@example.com",
            cache_dir=tmp_path,
            min_interval_sec=0.0,
            client=client,
        )
        assert len(calls) == 2
        assert html1 == html_body
        assert "Revenue increased 125.9%" in excerpt2.mda_summary
