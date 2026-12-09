"""SLO & Error-Budget Multi-Window Burn-Rate Calculator."""

from __future__ import annotations

from typing import Sequence


def compute_slo_burn_report(
    error_rates: Sequence[float],
    slo_target: float = 0.999,
    window_hours: float = 720.0,
) -> dict:
    """
    Computes multi-window error budget consumption and burn rate.
    `error_rates` are fractions in [0.0, 1.0] ordered chronologically (oldest -> newest).
    """
    if not error_rates:
        raise ValueError("error_rates must contain at least one sample")

    allowed_error_budget = max(1e-7, 1.0 - slo_target)
    overall_err = sum(error_rates) / len(error_rates)
    short_slice = error_rates[-max(1, len(error_rates) // 6) :]
    recent_err = sum(short_slice) / len(short_slice)

    overall_burn = overall_err / allowed_error_budget
    recent_burn = recent_err / allowed_error_budget
    budget_consumed_pct = min(100.0, (overall_err / allowed_error_budget) * 100.0)
    budget_remaining_pct = max(0.0, 100.0 - budget_consumed_pct)

    if recent_burn > 1.0:
        hours_to_exhaustion = round((budget_remaining_pct / 100.0) * window_hours / recent_burn, 2)
    else:
        hours_to_exhaustion = None

    if recent_burn >= 14.4:
        severity = "critical_page"
    elif recent_burn >= 6.0:
        severity = "high_ticket"
    elif recent_burn >= 2.0:
        severity = "elevated_watch"
    else:
        severity = "healthy"

    return {
        "slo_target": slo_target,
        "allowed_error_budget": round(allowed_error_budget, 6),
        "observed_error_rate": round(overall_err, 6),
        "recent_error_rate": round(recent_err, 6),
        "overall_burn_rate": round(overall_burn, 3),
        "recent_burn_rate": round(recent_burn, 3),
        "budget_consumed_pct": round(budget_consumed_pct, 2),
        "budget_remaining_pct": round(budget_remaining_pct, 2),
        "hours_to_exhaustion": hours_to_exhaustion,
        "severity": severity,
    }
