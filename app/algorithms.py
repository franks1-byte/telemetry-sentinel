"""Pure-Python time-series anomaly detection, change-point, and forecasting algorithms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, median, stdev
from typing import Sequence


@dataclass(frozen=True)
class AnomalyPoint:
    index: int
    value: float
    score: float
    method: str
    direction: str


def detect_modified_zscore(
    values: Sequence[float], threshold: float = 3.2
) -> list[AnomalyPoint]:
    """Detects point spikes/drops using Median Absolute Deviation (MAD)."""
    if len(values) < 4:
        return []

    med = median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = median(abs_devs)

    if mad > 1e-9:
        scale = mad / 0.6745
        center = med
        method = "modified_zscore"
    else:
        sd = stdev(values)
        if sd <= 1e-9:
            return []
        scale = sd
        center = mean(values)
        method = "zscore_fallback"

    anomalies: list[AnomalyPoint] = []
    for idx, val in enumerate(values):
        z = (val - center) / scale
        if abs(z) >= threshold:
            anomalies.append(
                AnomalyPoint(
                    index=idx,
                    value=val,
                    score=round(abs(z), 4),
                    method=method,
                    direction="spike" if z > 0 else "drop",
                )
            )
    return anomalies


def ewma_control_chart(
    values: Sequence[float], alpha: float = 0.28, sigma_mult: float = 2.6
) -> dict:
    """Computes EWMA centerline, upper/lower control limits, and out-of-control indices."""
    if len(values) < 2:
        return {"ewma": list(values), "ucl": list(values), "lcl": list(values), "anomalies": []}

    baseline_sd = stdev(values[: max(2, min(len(values), 12))])
    if baseline_sd <= 1e-9:
        baseline_sd = stdev(values)

    ewma_vals: list[float] = []
    ucl: list[float] = []
    lcl: list[float] = []
    anomalies: list[AnomalyPoint] = []

    current = values[0]
    for idx, val in enumerate(values):
        if idx > 0:
            current = alpha * val + (1.0 - alpha) * current
        variance_factor = math.sqrt((alpha / (2.0 - alpha)) * (1.0 - (1.0 - alpha) ** (2 * (idx + 1))))
        band = sigma_mult * baseline_sd * max(variance_factor, 0.15)
        upper = current + band
        lower = current - band
        ewma_vals.append(round(current, 4))
        ucl.append(round(upper, 4))
        lcl.append(round(lower, 4))

        if baseline_sd > 1e-9 and (val > upper or val < lower):
            score = abs(val - current) / max(band / sigma_mult, 1e-9)
            anomalies.append(
                AnomalyPoint(
                    index=idx,
                    value=val,
                    score=round(score, 4),
                    method="ewma_control",
                    direction="spike" if val > upper else "drop",
                )
            )

    return {"ewma": ewma_vals, "ucl": ucl, "lcl": lcl, "anomalies": anomalies}


def cusum_changepoints(
    values: Sequence[float], k_sigma: float = 0.5, h_sigma: float = 4.0
) -> list[dict]:
    """Two-sided tabular CUSUM for detecting sustained mean regime shifts."""
    if len(values) < 6:
        return []

    ref_window = values[: max(4, len(values) // 3)]
    mu = mean(ref_window)
    sd = stdev(ref_window)
    if sd <= 1e-9:
        sd = stdev(values)
    if sd <= 1e-9:
        return []

    k = k_sigma * sd
    h = h_sigma * sd
    s_pos = 0.0
    s_neg = 0.0
    shifts: list[dict] = []

    for idx, val in enumerate(values):
        s_pos = max(0.0, s_pos + (val - mu - k))
        s_neg = max(0.0, s_neg + (mu - k - val))
        if s_pos > h:
            shifts.append({"index": idx, "direction": "upward_shift", "statistic": round(s_pos / sd, 3)})
            s_pos = 0.0
        elif s_neg > h:
            shifts.append({"index": idx, "direction": "downward_shift", "statistic": round(s_neg / sd, 3)})
            s_neg = 0.0

    return shifts


def holt_linear_forecast(
    values: Sequence[float], horizon: int = 8, alpha: float = 0.35, beta: float = 0.15
) -> dict:
    """Holt double-exponential smoothing forecast with expanding 95% confidence bands."""
    if not values:
        return {"forecast": [], "upper_95": [], "lower_95": [], "rmse": 0.0}
    if len(values) == 1:
        v = round(values[0], 4)
        return {
            "forecast": [v] * horizon,
            "upper_95": [v] * horizon,
            "lower_95": [v] * horizon,
            "rmse": 0.0,
        }

    level = values[0]
    trend = values[1] - values[0]
    sq_errors: list[float] = []

    for idx in range(1, len(values)):
        one_step = level + trend
        err = values[idx] - one_step
        sq_errors.append(err * err)

        prev_level = level
        level = alpha * values[idx] + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend

    rmse = math.sqrt(sum(sq_errors) / len(sq_errors)) if sq_errors else 0.0

    forecast: list[float] = []
    upper_95: list[float] = []
    lower_95: list[float] = []
    for step in range(1, horizon + 1):
        pred = level + step * trend
        margin = 1.96 * rmse * math.sqrt(step)
        forecast.append(round(pred, 4))
        upper_95.append(round(pred + margin, 4))
        lower_95.append(round(pred - margin, 4))

    return {
        "forecast": forecast,
        "upper_95": upper_95,
        "lower_95": lower_95,
        "rmse": round(rmse, 4),
    }
