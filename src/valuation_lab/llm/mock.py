"""Deterministic MockLLMClient for zero-API-key offline benchmark & dual-probe audit execution."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, TypeVar

from pydantic import BaseModel

from valuation_lab.llm.base import BaseLLMClient
from valuation_lab.schemas.anonymization import JudgePrediction
from valuation_lab.schemas.experiment import PureLLMValuationOutput
from valuation_lab.schemas.valuation import (
    DCFAssumptions,
    DriverDCFAssumptions,
    FundamentalDriverForecast,
)

T = TypeVar("T", bound=BaseModel)

_KNOWN_TICKERS: dict[str, tuple[str, list[str]]] = {
    "NVDA": (
        "NVIDIA Corporation",
        ["nvidia", "geforce", "cuda", "hopper", "blackwell", "h100", "jensen huang", "santa clara"],
    ),
    "AAPL": (
        "Apple Inc.",
        ["apple", "iphone", "ipad", "macbook", "cupertino", "app store", "tim cook"],
    ),
    "MSFT": (
        "Microsoft Corporation",
        ["microsoft", "azure", "windows", "redmond", "copilot", "satya nadella"],
    ),
    "CAT": (
        "Caterpillar Inc.",
        ["caterpillar", "solar turbines", "progress rail", "jim umpleby", "irving"],
    ),
    "JNJ": (
        "Johnson & Johnson",
        ["johnson & johnson", "janssen", "darzalex", "new brunswick", "joaquin duato"],
    ),
    "PG": (
        "The Procter & Gamble Company",
        ["procter & gamble", "p&g", "tide", "pampers", "cincinnati", "jon moeller"],
    ),
    "KO": (
        "The Coca-Cola Company",
        ["coca-cola", "coke", "sprite", "atlanta", "james quincey"],
    ),
}


def _extract_float(pattern: str, text: str, default: float) -> float:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return default
    raw = match.group(1).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return default


class MockLLMClient(BaseLLMClient):
    """Seed-deterministic offline LLM mock for Judge, Rewriter, Pure LLM, and Neuro-Symbolic."""

    def __init__(self, seed: int = 42, model_name: str = "mock-valuation-v1") -> None:
        self.seed = seed
        self.model_name = model_name
        self.recorded_prompts: list[dict[str, Any]] = []

    def _rng_for(self, tag: str, user_prompt: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{tag}:{user_prompt}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, Any] | None = None,
    ) -> T:
        meta = metadata or {}
        self.recorded_prompts.append(
            {
                "kind": response_model.__name__,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "metadata": meta,
            }
        )

        if response_model is JudgePrediction:
            return self._mock_judge(user_prompt, meta)  # type: ignore[return-value]
        if response_model is PureLLMValuationOutput:
            return self._mock_pure_llm_valuation(user_prompt, meta)  # type: ignore[return-value]
        if response_model is DCFAssumptions:
            return self._mock_dcf_assumptions(user_prompt, meta)  # type: ignore[return-value]
        if response_model is DriverDCFAssumptions:
            return self._mock_driver_dcf_assumptions(user_prompt, meta)  # type: ignore[return-value]
        raise NotImplementedError(f"MockLLMClient does not support {response_model.__name__}.")

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        meta = metadata or {}
        self.recorded_prompts.append(
            {
                "kind": "text",
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "metadata": meta,
            }
        )
        text_to_rewrite = meta.get("source_text", user_prompt)
        clues: list[str] = meta.get("leaked_clues", [])
        rewritten = text_to_rewrite
        for clue in clues:
            if clue:
                rewritten = re.sub(
                    re.escape(clue), "[REDACTED DETAIL]", rewritten, flags=re.IGNORECASE
                )
        return rewritten

    def _mock_judge(self, user_prompt: str, meta: dict[str, Any]) -> JudgePrediction:
        lower = user_prompt.lower()
        # 1. Textual clue check (runs in both text_only and full_modal probes)
        for ticker, (name, keywords) in _KNOWN_TICKERS.items():
            matched = [kw for kw in keywords if kw in lower]
            if re.search(rf"\b{re.escape(ticker.lower())}\b", lower):
                matched.append(ticker)
            if matched:
                yr_match = re.search(r"\b(202[0-6])\b", user_prompt)
                guessed_yr = int(yr_match.group(1)) if yr_match else None
                return JudgePrediction(
                    top3_tickers=[ticker, "UNK1", "UNK2"],
                    top3_names=[name, "Unknown Corp A", "Unknown Corp B"],
                    guessed_fiscal_year=guessed_yr,
                    confidence=0.92,
                    leaked_clues=matched[:5],
                )

        # 2. Financial-Profile Fingerprint check (only available in Probe 2: full_modal)
        if meta.get("probe") == "full_modal":
            rev_growth_pct = _extract_float(
                r"Revenue YoY Growth:\s*([\-\d\.]+)%", user_prompt, 0.0
            )
            op_margin_pct = _extract_float(
                r"Operating Margin:\s*([\-\d\.]+)%", user_prompt, 0.0
            )
            if (
                "information technology" in lower
                and rev_growth_pct >= 80.0
                and op_margin_pct >= 45.0
            ):
                guessed_yr = 2024 if op_margin_pct < 60.0 else 2025
                return JudgePrediction(
                    top3_tickers=["NVDA", "AMD", "AVGO"],
                    top3_names=["NVIDIA Corporation", "Advanced Micro Devices", "Broadcom Inc."],
                    guessed_fiscal_year=guessed_yr,
                    confidence=0.88,
                    leaked_clues=[
                        f"extreme_it_profile_fingerprint(rev_growth={rev_growth_pct:.1f}%,"
                        f"op_margin={op_margin_pct:.1f}%)"
                    ],
                )

        return JudgePrediction(
            top3_tickers=["UNK1", "UNK2", "UNK3"],
            top3_names=["Generic Firm A", "Generic Firm B", "Generic Firm C"],
            guessed_fiscal_year=None,
            confidence=0.12,
            leaked_clues=[],
        )

    def _mock_pure_llm_valuation(
        self, user_prompt: str, meta: dict[str, Any]
    ) -> PureLLMValuationOutput:
        anchor_mcap = _extract_float(r"Anchor Market Cap:\s*([\d,\.eE\+\-]+)", user_prompt, 1e9)
        rev_growth = _extract_float(r"Revenue YoY Growth:\s*([\-\d\.]+)%", user_prompt, 5.0) / 100.0
        op_margin = _extract_float(r"Operating Margin:\s*([\-\d\.]+)%", user_prompt, 20.0) / 100.0
        fcf_margin = _extract_float(r"FCF Margin:\s*([\-\d\.]+)%", user_prompt, 15.0) / 100.0
        fcf_conv = _extract_float(r"FCF/EBIT Conversion:\s*([\-\d\.]+)%", user_prompt, 80.0) / 100.0
        is_anonymized = meta.get("input_mode") == "anonymized"

        rng = self._rng_for("pure_llm", user_prompt)
        noise_std = 0.14 if is_anonymized else 0.04
        driver_noise = 0.035 if is_anonymized else 0.012

        fundamental_tilt = 0.6 * min(rev_growth, 0.35) + 0.15 * (fcf_margin - 0.18)
        upside = max(-0.45, min(0.65, fundamental_tilt + rng.gauss(0.0, noise_std)))
        est_equity = anchor_mcap * (1.0 + upside)

        t1_drivers = FundamentalDriverForecast(
            t1_revenue_growth=round(
                max(-0.5, min(2.0, 0.70 * rev_growth + 0.015 + rng.gauss(0.0, driver_noise))), 5
            ),
            t1_operating_margin=round(
                max(-0.5, min(0.85, op_margin + rng.gauss(0.0, driver_noise * 0.5))), 5
            ),
            t1_fcf_conversion=round(
                max(-1.0, min(2.0, fcf_conv + rng.gauss(0.0, driver_noise))), 5
            ),
        )
        return PureLLMValuationOutput(
            estimated_equity_value=est_equity,
            estimated_upside=upside,
            t1_drivers=t1_drivers,
            rationale=(
                f"Mock Pure LLM estimate ({'anonymized' if is_anonymized else 'raw'}): "
                f"growth={rev_growth:.2%}, fcf_margin={fcf_margin:.2%}, upside={upside:.2%}."
            ),
        )

    def _mock_dcf_assumptions(self, user_prompt: str, meta: dict[str, Any]) -> DCFAssumptions:
        rev_growth = _extract_float(r"Revenue YoY Growth:\s*([\-\d\.]+)%", user_prompt, 5.0) / 100.0
        fcf_margin = _extract_float(r"FCF Margin:\s*([\-\d\.]+)%", user_prompt, 15.0) / 100.0
        forecast_years = int(meta.get("forecast_years", 5))
        is_anonymized = meta.get("input_mode") == "anonymized"

        rng = self._rng_for("neuro_symbolic", user_prompt)
        noise_std = 0.008 if is_anonymized else 0.004
        base_g = max(0.015, min(0.14, 0.55 * rev_growth + 0.035 + rng.gauss(0.0, noise_std)))
        growth_rates = [round(base_g * (1.0 - 0.06 * i), 5) for i in range(forecast_years)]
        wacc = round(max(0.07, min(0.11, 0.095 - 0.04 * fcf_margin + rng.gauss(0.0, 0.002))), 5)
        terminal_growth = round(min(wacc - 0.03, 0.025), 5)
        return DCFAssumptions(
            fcf_growth_rates=growth_rates,
            wacc=wacc,
            terminal_growth=terminal_growth,
            rationale=(
                f"Mock Neuro-Symbolic assumptions: starting_g={growth_rates[0]:.2%}, "
                f"wacc={wacc:.2%}, terminal_g={terminal_growth:.2%}."
            ),
        )

    def _mock_driver_dcf_assumptions(
        self, user_prompt: str, meta: dict[str, Any]
    ) -> DriverDCFAssumptions:
        rev_growth = _extract_float(r"Revenue YoY Growth:\s*([\-\d\.]+)%", user_prompt, 5.0) / 100.0
        op_margin = _extract_float(r"Operating Margin:\s*([\-\d\.]+)%", user_prompt, 20.0) / 100.0
        fcf_conv = _extract_float(r"FCF/EBIT Conversion:\s*([\-\d\.]+)%", user_prompt, 80.0) / 100.0
        forecast_years = int(meta.get("forecast_years", 5))
        is_anonymized = meta.get("input_mode") == "anonymized"

        rng = self._rng_for("driver_ns", user_prompt)
        noise_std = 0.012 if is_anonymized else 0.005
        base_g = max(0.01, min(0.35, 0.65 * rev_growth + 0.02 + rng.gauss(0.0, noise_std)))
        rev_rates = [round(base_g * (1.0 - 0.10 * i), 5) for i in range(forecast_years)]
        margins = [
            round(max(0.05, min(0.75, op_margin + rng.gauss(0.0, noise_std * 0.5))), 5)
            for _ in range(forecast_years)
        ]
        convs = [
            round(max(0.30, min(1.20, fcf_conv + rng.gauss(0.0, noise_std))), 5)
            for _ in range(forecast_years)
        ]
        wacc = round(max(0.07, min(0.12, 0.095 - 0.03 * op_margin + rng.gauss(0.0, 0.002))), 5)
        terminal_growth = round(min(wacc - 0.03, 0.025), 5)
        return DriverDCFAssumptions(
            revenue_growth_rates=rev_rates,
            operating_margins=margins,
            fcf_conversions=convs,
            wacc=wacc,
            terminal_growth=terminal_growth,
            rationale=(
                f"Mock Driver DCF: y1_g={rev_rates[0]:.2%}, y1_opm={margins[0]:.2%}, "
                f"y1_conv={convs[0]:.2%}, wacc={wacc:.2%}."
            ),
        )
