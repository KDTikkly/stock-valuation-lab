# Repository Guidelines (`stock-valuation-lab`)

This repository is an academic research benchmark (**Anti-Leakage Corporate Valuation Benchmark**) evaluating LLM fundamental corporate valuation under strict Point-in-Time and zero memory-leakage constraints.

## Long-Term Collaboration & Engineering Rules

1. **Single-Module Incremental Delivery**
   - Break work into small, independently verifiable milestones.
   - Align on critical design trade-offs via `/plan` before writing code; avoid cross-module scope creep.
2. **Strict Anti-Leakage & Point-in-Time Invariants**
   - Anonymized inputs MUST NEVER expose `diluted_shares`, `share_price`, unscaled monetary amounts, calendar fiscal years, or exact daily 10Y Treasury yields.
   - All financial and market model inputs MUST satisfy `date <= filing_date` (zero lookahead); `T+1` fundamentals and post-filing returns MUST remain isolated inside `GroundTruth`.
   - Any new feature touching data, anonymization, or valuation MUST pass `tests/unit/test_lookahead.py` and `tests/unit/test_scale_invariance.py` (`< 1e-6` error under arbitrary scaling factor `k`).
3. **Mandatory Verification Gate**
   - After every milestone or code change, run both:
     - `uv run pytest`
     - `uv run ruff check src tests`
   - Report full test results and changed files before proceeding.
4. **Git & Public Repository Hygiene**
   - Never commit `.env`, API keys, `.cache/` (LLM response caches), `data/snapshots/` (cached SEC filings/snapshots), or `runs/` (experiment outputs).
   - Never run `git push` automatically after completing a milestone; report results first and wait for explicit user confirmation before committing and pushing.
