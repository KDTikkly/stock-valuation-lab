"""Non-LLM deterministic mechanical baselines (zero memory leakage reference benchmarks)."""

from __future__ import annotations

from valuation_lab.schemas.anonymization import AnonymizedModelInput
from valuation_lab.schemas.financials import FinancialModelInput
from valuation_lab.schemas.valuation import DCFResult, DriverDCFAssumptions
from valuation_lab.valuation.dcf import run_driver_dcf_from_input


class NaiveExtrapolationDCF:
    """Pure-Python mechanical baseline extrapolating T-2..T historical averages into 3-driver DCF.

    Properties:
      - Computes historical mean revenue growth, mean operating margin, and mean FCF/EBIT
        conversion strictly from scale-invariant ratios.
      - Clamps Year-1 revenue growth to [rev_growth_floor, rev_growth_cap] (default [-0.15, 0.35])
        and linearly fades toward terminal_growth over the explicit forecast period, preventing
        valuation explosion on hyper-growth outliers (e.g. NVDA).
      - Handles EBIT <= 0 loss-making periods safely via deterministic fallback conversion.
      - Uses fixed constant WACC & terminal_growth, guaranteeing exact Leakage Gap == 0.0
        between Raw and Anonymized inputs under any positive scaling factor k.
    """

    def __init__(
        self,
        *,
        forecast_years: int = 5,
        wacc: float = 0.09,
        terminal_growth: float = 0.025,
        rev_growth_floor: float = -0.15,
        rev_growth_cap: float = 0.35,
        op_margin_floor: float = 0.02,
        op_margin_cap: float = 0.80,
        fcf_conv_floor: float = 0.20,
        fcf_conv_cap: float = 1.50,
        fallback_fcf_conversion: float = 0.70,
    ) -> None:
        if terminal_growth >= wacc:
            raise ValueError(f"terminal_growth ({terminal_growth}) must be < wacc ({wacc}).")
        if forecast_years < 1:
            raise ValueError(f"forecast_years must be >= 1, got {forecast_years}.")
        self.forecast_years = forecast_years
        self.wacc = wacc
        self.terminal_growth = terminal_growth
        self.rev_growth_floor = rev_growth_floor
        self.rev_growth_cap = rev_growth_cap
        self.op_margin_floor = op_margin_floor
        self.op_margin_cap = op_margin_cap
        self.fcf_conv_floor = fcf_conv_floor
        self.fcf_conv_cap = fcf_conv_cap
        self.fallback_fcf_conversion = fallback_fcf_conversion

    def build_assumptions(
        self, model_input: FinancialModelInput | AnonymizedModelInput
    ) -> DriverDCFAssumptions:
        """Derive scale-invariant 3-driver DCF assumptions purely from T-2..T history."""
        history = model_input.history
        if len(history) < 2:
            raise ValueError("At least 2 fiscal years of history are required.")

        # 1. Historical mean YoY revenue growth -> clamp to [-0.15, 0.35] -> linear fade to g_inf
        rev_growths = [
            (history[i].revenue / history[i - 1].revenue) - 1.0
            for i in range(1, len(history))
        ]
        mean_rev_g = sum(rev_growths) / len(rev_growths)
        y1_rev_g = max(self.rev_growth_floor, min(self.rev_growth_cap, mean_rev_g))

        faded_growths = [
            y1_rev_g + (self.terminal_growth - y1_rev_g) * (step / self.forecast_years)
            for step in range(self.forecast_years)
        ]

        # 2. Historical mean operating margin -> clamped for numerical stability on loss-makers
        op_margins = [rec.operating_income / rec.revenue for rec in history]
        mean_opm = sum(op_margins) / len(op_margins)
        clamped_opm = max(self.op_margin_floor, min(self.op_margin_cap, mean_opm))

        # 3. Historical mean FCF / EBIT conversion across positive-EBIT years (EBIT <= 0 safe)
        valid_convs = [
            rec.free_cash_flow / rec.operating_income
            for rec in history
            if rec.operating_income > 0
        ]
        if valid_convs:
            mean_conv = sum(valid_convs) / len(valid_convs)
            clamped_conv = max(self.fcf_conv_floor, min(self.fcf_conv_cap, mean_conv))
        else:
            clamped_conv = self.fallback_fcf_conversion

        return DriverDCFAssumptions(
            revenue_growth_rates=faded_growths,
            operating_margins=[clamped_opm] * self.forecast_years,
            fcf_conversions=[clamped_conv] * self.forecast_years,
            wacc=self.wacc,
            terminal_growth=self.terminal_growth,
            rationale=(
                f"NaiveExtrapolationDCF: mean_hist_g={mean_rev_g:.2%} -> y1_g={y1_rev_g:.2%} "
                f"(linear fade to {self.terminal_growth:.2%}), opm={clamped_opm:.2%}, "
                f"fcf_conv={clamped_conv:.2%}, fixed_wacc={self.wacc:.2%}."
            ),
        )

    def evaluate(
        self, model_input: FinancialModelInput | AnonymizedModelInput
    ) -> tuple[DriverDCFAssumptions, DCFResult]:
        """Run deterministic mechanical baseline and return (assumptions, DCFResult)."""
        assumptions = self.build_assumptions(model_input)
        dcf_res = run_driver_dcf_from_input(model_input, assumptions)
        return assumptions, dcf_res
