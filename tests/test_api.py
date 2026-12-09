"""Automated unit & FastAPI handler/OpenAPI tests for Telemetry Sentinel."""

import pytest
from pydantic import ValidationError

from app.algorithms import (
    cusum_changepoints,
    detect_modified_zscore,
    ewma_control_chart,
    holt_linear_forecast,
)
from app.main import (
    AnalyzeRequest,
    IngestPointRequest,
    SloRequest,
    analyze_series,
    app,
    calculate_slo_burn,
    dashboard,
    get_service_report,
    health,
    ingest_point,
    list_services,
)
from app.slo import compute_slo_burn_report


def test_modified_zscore_detects_clear_spike_and_handles_constant_series():
    series = [10.0, 10.2, 9.9, 10.1, 10.0, 48.5, 10.1, 9.8, 10.0]
    anomalies = detect_modified_zscore(series, threshold=3.2)
    assert len(anomalies) == 1
    assert anomalies[0].index == 5
    assert anomalies[0].direction == "spike"

    assert detect_modified_zscore([5.0, 5.0, 5.0, 5.0, 5.0]) == []


def test_ewma_and_cusum_detect_regime_shift():
    baseline = [20.0, 20.5, 19.6, 20.1, 19.8, 20.2, 20.0, 19.7]
    shifted = [34.0, 35.2, 34.8, 36.1, 35.5, 36.0, 35.7, 36.4]
    combined = baseline + shifted

    ewma = ewma_control_chart(combined)
    assert len(ewma["ewma"]) == len(combined)
    assert len(ewma["anomalies"]) >= 1

    shifts = cusum_changepoints(combined)
    assert any(s["direction"] == "upward_shift" and s["index"] >= 8 for s in shifts)


def test_holt_linear_forecast_captures_linear_trend():
    linear = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    res = holt_linear_forecast(linear, horizon=3)
    assert len(res["forecast"]) == 3
    assert res["forecast"][0] > 22.0
    assert res["upper_95"][2] >= res["forecast"][2] >= res["lower_95"][2]


def test_slo_burn_rate_critical_severity():
    rates = [0.0005] * 20 + [0.02, 0.025, 0.03, 0.028]
    report = compute_slo_burn_report(rates, slo_target=0.999)
    assert report["severity"] == "critical_page"
    assert report["recent_burn_rate"] >= 14.4
    assert report["hours_to_exhaustion"] is not None


def test_fastapi_endpoints_end_to_end():
    openapi_paths = app.openapi()["paths"]
    for expected_path in (
        "/api/health",
        "/api/services",
        "/api/services/{service_id}/report",
        "/api/ingest",
        "/api/analyze",
        "/api/slo/burn-rate",
    ):
        assert expected_path in openapi_paths

    html = dashboard()
    assert "Telemetry Sentinel" in html

    assert health()["status"] == "ok"
    assert len(list_services()["services"]) >= 3

    report = get_service_report("checkout-api")
    assert len(report["analysis"]["mad_anomalies"]) >= 2

    ingest = ingest_point(
        IngestPointRequest(service_id="payments-worker", value=82.5, error_rate=0.002)
    )
    assert ingest["points_count"] == 1

    analyze = analyze_series(
        AnalyzeRequest(values=[10, 11, 10, 12, 95, 11, 10], forecast_horizon=4)
    )
    assert len(analyze["forecast"]["forecast"]) == 4

    slo = calculate_slo_burn(SloRequest(error_rates=[0.0005] * 10 + [0.02, 0.025]))
    assert slo["severity"] == "critical_page"

    with pytest.raises(ValidationError):
        AnalyzeRequest(values=[1.0])
