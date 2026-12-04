# stock-valuation-lab

**Anti-Leakage Corporate Valuation Benchmark (v0.1 MVP)** — An open-source academic research framework for rigorously evaluating Large Language Models' fundamental corporate valuation capabilities under **zero memory leakage** and **strict Point-in-Time (no lookahead)** conditions, including **Financial-Profile Fingerprint** stratification (`Tier 1` vs. `Tier 2`).

## Research Question (RQ)

How do LLMs perform when valuing public companies from **Raw 10-K financials** vs. **Dual Anti-Leakage Anonymized financials** (Scale-Invariant Numerical Perturbation + Dual-Probe Adversarial Entity Neutering), comparing:
1. **Pure LLM**: Predicts `T+1` fundamental drivers and end-to-end Total Equity Value directly from statements and 10-K excerpts.
2. **Neuro-Symbolic**: LLM predicts 5-year fundamental driver assumptions (`revenue_growth`, `operating_margin`, `fcf_conversion = FCF / EBIT`, `WACC`, `terminal_growth`), executed by a decoupled, deterministic Python three-driver DCF / Reverse DCF engine.

And crucially: **do extreme mega-cap outliers (e.g., `NVDA`) still leak identity via their scale-invariant financial ratios (`Financial-Profile Fingerprint`) even after clean text neutering and numerical scaling?**

## Key Design Highlights

- **Strict Point-in-Time & Dual-Anchored Ground Truth (`data/`)**:
  - Pure SEC EDGAR XBRL declarative tag-priority parser (`configs/xbrl_tag_map.yaml`), enforcing `filed_date <= filing_date_T` with zero non-SEC financial fallback.
  - `yfinance` used exclusively for historical daily prices, matched SPDR Sector ETFs (`XLK`, `XLI`, `XLV`, `XLP`, `XLY`), and `^TNX` 10Y Treasury yield strictly aligned by `filing_date_T`.
  - Temporal split tagging (`in_cutoff` / `post_cutoff`) with `Optional` dual ground truths:
    1. **Fundamental Truth (`T+1`)**: realized revenue growth, operating margin, and `FCF / EBIT` conversion from the subsequent `T+1` 10-K.
    2. **Market Truth**: `filing_date + 1d` Total Market Cap consensus and 6M / 12M **sector-neutral excess returns** (`stock_return - sector_etf_return`).
- **Dual Anti-Leakage & Dual-Probe Tier 1 / Tier 2 Audit (`anonymizer/`)**:
  - **Numerical Perturbation**: Fixed-seed constant $k$ scales all absolute monetary figures; fiscal years shift to `T-2 / T-1 / T`; 10Y risk-free rate is quantized into 50bps buckets; `diluted_shares` and `share_price` are strictly omitted from anonymized inputs (valuation operates at Total Equity Value / Market Cap level).
  - **Probe 1 (Text-Only Loop, `max_rounds = 3`)**: Stage 1 deterministic scrubbing (company, ticker, CIK, brands, executives, geo terms, calendar years, raw `$` amounts) + Judge–Rewriter loop on text + sector only, stopping as soon as text-only Top-3 misses.
  - **Probe 2 (Full-Modal Fingerprint Audit)**: Independent Judge evaluates the complete anonymized input (neutered text + scaled financials + scale-invariant ratios + 50bps rate bucket) for entity (`@1`/`@3`) and fiscal-year (`exact`/`±1y`) identification, stratifying samples into **`tier_1`** (clean) vs. **`tier_2`** (`profile_fingerprint` or `residual_text`).
- **Deterministic Valuation Engine (`valuation/`)**:
  - Pure Python three-driver closed-form DCF (`Revenue -> EBIT -> FCF`), direct FCF DCF, Brent-method Reverse DCF, and financial ratios with explicit `EBIT <= 0` guardrails (`fcf_conversion_flag = "non_positive_ebit"`).
- **2×2 Experiment Runner & Stratified Metrics (`experiments/`, `eval/`)**:
  - YAML-configured 2×2 matrix with deterministic `MockLLMClient` (zero API key) plus OpenAI & Gemini adapters.
  - Outputs `results.jsonl`, `summary.csv`, `tier_summary.csv`, and `report.json` with Entity/Year Identification Rate, `T+1` driver **MAE / Median AE / MAPE**, Valuation MAPE / Median APE, 6M/12M excess-return **Spearman Rank IC**, and **overall / Tier 1 / Tier 2 / temporal Leakage Gaps**.

## Quickstart (Zero API Key Required)

```bash
# 1. Install dependencies with uv (Python 3.11+)
uv sync --python 3.11 --extra dev

# 2. Run the full test suite (anti-lookahead, scale-invariance < 1e-6, Tier 1/2 audit, 2x2 e2e)
uv run pytest -v

# 3. Run linter
uv run ruff check src tests

# 4. Run Dual-Probe Tier 1 / Tier 2 audit demo on NVDA_2024
uv run python -m valuation_lab.cli audit --snapshot data/fixtures/NVDA_2024.json --seed 42 --provider mock

# 5. Run the complete offline 2x2 benchmark on bundled fixtures
uv run python -m valuation_lab.cli run-exp --config configs/exp_2x2_mock.yaml
```

### Fetching Live SEC EDGAR + yfinance Snapshots

```bash
uv run python -m valuation_lab.cli fetch --universe configs/universe_v01.yaml --user-agent "YourName your@email.com"
```

### Running with OpenAI or Gemini

Set `OPENAI_API_KEY` or `GEMINI_API_KEY` and set `llm.provider` / `llm.model` in your experiment YAML config.

## License

This project is licensed under the [MIT License](LICENSE).
