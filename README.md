# stock-valuation-lab

**Anti-Leakage Corporate Valuation Benchmark (v0.2)** — An open-source academic research framework for rigorously evaluating Large Language Models' fundamental corporate valuation capabilities under **zero memory leakage** and **strict Point-in-Time (no lookahead)** conditions, including **Financial-Profile Fingerprint** stratification (`Tier 1` vs. `Tier 2`).

## Research Question (RQ)

How do LLMs perform when valuing public companies from **Raw 10-K financials** vs. **Dual Anti-Leakage Anonymized financials** (Scale-Invariant Numerical Perturbation + Dual-Probe Adversarial Entity Neutering), comparing:
1. **Pure LLM**: Predicts `T+1` fundamental drivers and end-to-end Total Equity Value directly from statements and 10-K excerpts.
2. **Neuro-Symbolic**: LLM predicts 5-year fundamental driver assumptions (`revenue_growth`, `operating_margin`, `fcf_conversion = FCF / EBIT`, `WACC`, `terminal_growth`), executed by a decoupled, deterministic Python three-driver DCF / Reverse DCF engine.
3. **Naive Extrapolation Baseline (`naive_dcf`)**: Pure-Python mechanical extrapolation of `T-2..T` averages with linear revenue-growth fade (`[-15%, +35%] -> terminal_growth`) and fixed WACC, serving as a zero-leakage (`Leakage Gap == 0`) reference benchmark.

## Key Design Highlights

- **Strict Point-in-Time & Dual-Anchored Ground Truth (`data/`)**:
  - Pure SEC EDGAR XBRL declarative tag-priority parser (`configs/xbrl_tag_map.yaml`) + rate-limited, cached 10-K HTML Item 1 & Item 7 extractor (`data/filing_text.py`, TOC-skipping, `<= 3,000 tokens`).
  - `yfinance` used exclusively for historical daily prices, matched SPDR Sector ETFs (`XLK`, `XLI`, `XLV`, `XLP`, `XLY`), and `^TNX` 10Y Treasury yield strictly aligned by `filing_date_T`.
  - Temporal split tagging (`in_cutoff` / `post_cutoff`) with `Optional` dual ground truths (`T+1` fundamental drivers + 6M/12M sector-neutral excess returns).
- **Dual Anti-Leakage & Dual-Probe Tier 1 / Tier 2 Audit (`anonymizer/`)**:
  - Fixed-seed constant `k` scales all absolute monetary figures (in both financial tables and 10-K prose -> `SCU`), shifts fiscal years to `T-2 / T-1 / T`, quantizes 10Y risk-free rate into 50bps buckets, and strictly hides `diluted_shares` and per-share prices.
  - **Probe 1 (Text-Only, `max_rounds = 3`)** + **Probe 2 (Full-Modal Fingerprint Audit)** automatically stratifying samples into **`tier_1`** (clean) vs. **`tier_2`** (`profile_fingerprint` or `residual_text`).
- **Live Pilot Guardrails (`llm/`, `experiments/`, `eval/`)**:
  - Provider-agnostic adapters for **DeepSeek** (`deepseek-chat` & `deepseek-reasoner` with `reasoning_content` retention and Markdown-fence tolerant JSON extraction), OpenAI, Gemini, and offline deterministic `MockLLMClient`.
  - Decoupled `judge_llm` vs. `eval_llm` configuration so cross-model experiments share identical anonymized inputs and Tier 1/2 stratification.
  - Disk-backed idempotent response cache (`.cache/llm_responses/`, keyed by model, inference `temperature`, prompt hash, sample ID, and seed; never caches 429/5xx errors) + USD/token `cost_ledger.json` + `parse_failure_rate` / `invalid_dcf_rate` tracking.

## Quickstart (Zero API Key Required)

```bash
# 1. Install dependencies with uv (Python 3.11+)
uv sync --python 3.11 --extra dev

# 2. Run the full test suite & linter
uv run pytest -v
uv run ruff check src tests

# 3. Inspect CLI entry point
uv run valuation-lab --help

# 4. Run Dual-Probe Tier 1 / Tier 2 audit demo on NVDA_2024
uv run valuation-lab audit --snapshot data/fixtures/NVDA_2024.json --seed 42 --provider mock

# 5. Run the complete offline 2x2 + Naive baseline benchmark on bundled fixtures
uv run valuation-lab run-exp --config configs/exp_2x2_mock.yaml
```

### Running the v0.2 DeepSeek Live Pilot

```bash
# Set DEEPSEEK_API_KEY in your environment (never commit keys or .env)
uv run valuation-lab run-exp --config configs/exp_2x2_deepseek_pilot.yaml --cache-dir .cache/llm_responses --output-dir runs
```

### Fetching Live SEC EDGAR XBRL + 10-K Excerpts + yfinance Snapshots

```bash
uv run valuation-lab fetch --universe configs/universe_v01.yaml --user-agent "YourName your@email.com"
```

## License

This project is licensed under the [MIT License](LICENSE).
