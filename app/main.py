"""Telemetry Sentinel FastAPI Application — Anomaly Detection, Forecasting & SLO Burn-Rate API."""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from app.algorithms import (
    cusum_changepoints,
    detect_modified_zscore,
    ewma_control_chart,
    holt_linear_forecast,
)
from app.slo import compute_slo_burn_report
from app.store import TelemetryStore

app = FastAPI(
    title="Telemetry Sentinel API",
    version="1.0.0",
    description="Time-series anomaly detection (MAD Z-Score, EWMA, CUSUM), Holt forecasting, and SLO error-budget burn-rate analysis.",
)

store = TelemetryStore()


class AnalyzeRequest(BaseModel):
    values: list[float] = Field(..., min_length=2, max_length=2000)
    z_threshold: float = Field(default=3.2, ge=1.0, le=10.0)
    ewma_alpha: float = Field(default=0.28, ge=0.05, le=0.95)
    forecast_horizon: int = Field(default=8, ge=1, le=60)

    @field_validator("values")
    @classmethod
    def check_finite(cls, v: list[float]) -> list[float]:
        import math

        if any(not math.isfinite(x) for x in v):
            raise ValueError("All time-series values must be finite numbers.")
        return v


class IngestPointRequest(BaseModel):
    service_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    value: float
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    metric_name: str = Field(default="custom_metric", min_length=1, max_length=64)
    unit: str = Field(default="ms", min_length=1, max_length=16)
    slo_target: float = Field(default=0.999, gt=0.5, lt=1.0)


class SloRequest(BaseModel):
    error_rates: list[float] = Field(..., min_length=1, max_length=2000)
    slo_target: float = Field(default=0.999, gt=0.5, lt=1.0)
    window_hours: float = Field(default=720.0, gt=0.0, le=8760.0)


def _run_full_analysis(
    values: list[float], z_threshold: float = 3.2, ewma_alpha: float = 0.28, forecast_horizon: int = 8
) -> dict:
    mad_anomalies = [asdict(a) for a in detect_modified_zscore(values, threshold=z_threshold)]
    ewma_res = ewma_control_chart(values, alpha=ewma_alpha)
    ewma_anomalies = [asdict(a) for a in ewma_res["anomalies"]]
    changepoints = cusum_changepoints(values)
    forecast = holt_linear_forecast(values, horizon=forecast_horizon)
    return {
        "count": len(values),
        "latest": values[-1],
        "mad_anomalies": mad_anomalies,
        "ewma": {
            "centerline": ewma_res["ewma"],
            "ucl": ewma_res["ucl"],
            "lcl": ewma_res["lcl"],
            "anomalies": ewma_anomalies,
        },
        "cusum_changepoints": changepoints,
        "forecast": forecast,
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "telemetry-sentinel", "services_count": len(store.list_services())}


@app.get("/api/services")
def list_services() -> dict:
    return {"services": store.list_services()}


@app.get("/api/services/{service_id}/report")
def get_service_report(
    service_id: str,
    z_threshold: float = 3.2,
    forecast_horizon: int = 8,
) -> dict:
    stream = store.get_stream(service_id)
    if stream is None:
        raise HTTPException(status_code=404, detail=f"Service '{service_id}' not found")

    values = list(stream.values)
    analysis = _run_full_analysis(values, z_threshold=z_threshold, forecast_horizon=forecast_horizon)
    slo_report = compute_slo_burn_report(list(stream.error_rates), slo_target=stream.slo_target)
    return {
        "service_id": stream.service_id,
        "metric_name": stream.metric_name,
        "unit": stream.unit,
        "values": values,
        "analysis": analysis,
        "slo": slo_report,
    }


@app.post("/api/ingest")
def ingest_point(payload: IngestPointRequest) -> dict:
    stream = store.ingest(
        service_id=payload.service_id,
        value=payload.value,
        error_rate=payload.error_rate,
        metric_name=payload.metric_name,
        unit=payload.unit,
        slo_target=payload.slo_target,
    )
    return {
        "service_id": stream.service_id,
        "points_count": len(stream.values),
        "latest_value": stream.values[-1],
    }


@app.post("/api/analyze")
def analyze_series(payload: AnalyzeRequest) -> dict:
    return _run_full_analysis(
        payload.values,
        z_threshold=payload.z_threshold,
        ewma_alpha=payload.ewma_alpha,
        forecast_horizon=payload.forecast_horizon,
    )


@app.post("/api/slo/burn-rate")
def calculate_slo_burn(payload: SloRequest) -> dict:
    return compute_slo_burn_report(
        payload.error_rates,
        slo_target=payload.slo_target,
        window_hours=payload.window_hours,
    )


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Telemetry Sentinel — Anomaly &amp; SLO Intelligence</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, system-ui, sans-serif; }
    body { margin: 0; background: #050914; color: #e2e8f0; padding: 24px; }
    .wrap { max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
    .card { background: #0b1222; border: 1px solid #1e293b; border-radius: 12px; padding: 16px 20px; }
    .top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.35rem; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
    select, button, input { background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 8px 12px; }
    button { background: #38bdf8; color: #04111d; font-weight: 700; border: none; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
    .kpi { font-size: 1.3rem; font-weight: 800; margin-top: 4px; color: #38bdf8; }
    svg { width: 100%; height: 240px; background: #060b16; border: 1px solid #1e293b; border-radius: 10px; }
    .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; background: #1e293b; }
    @media (max-width: 780px) { .grid { grid-template-columns: 1fr 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card top">
      <div>
        <h1>Telemetry Sentinel</h1>
        <div class="muted">MAD Z-Score · EWMA Control Bounds · CUSUM Change-Points · Holt Forecasting · SLO Burn Rate</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <select id="svc-select"></select>
        <input id="inject-val" type="number" step="0.1" placeholder="Inject metric value" style="width:160px;" />
        <button id="inject-btn" type="button">Ingest Point</button>
        <a href="/docs" style="color:#38bdf8;font-size:0.85rem;margin-left:8px;">OpenAPI /docs</a>
      </div>
    </div>

    <div class="grid">
      <div class="card"><div class="muted">Latest Metric</div><div id="kpi-latest" class="kpi">—</div></div>
      <div class="card"><div class="muted">MAD / EWMA Anomalies</div><div id="kpi-anom" class="kpi">—</div></div>
      <div class="card"><div class="muted">Recent SLO Burn Rate</div><div id="kpi-burn" class="kpi">—</div></div>
      <div class="card"><div class="muted">SLO Status</div><div id="kpi-sev" class="kpi">—</div></div>
    </div>

    <div class="card">
      <div class="top" style="margin-bottom:10px;">
        <strong>Time-Series + EWMA Control Band + Holt 8-Step Forecast</strong>
        <span id="shifts-pill" class="pill">CUSUM Shifts: 0</span>
      </div>
      <svg id="chart" viewBox="0 0 900 240"></svg>
    </div>
  </div>

  <script>
    const svcSelect = document.getElementById('svc-select');
    const chart = document.getElementById('chart');

    async function loadServices() {
      const res = await fetch('/api/services');
      const data = await res.json();
      svcSelect.innerHTML = data.services.map(s => `<option value="${s.service_id}">${s.service_id} (${s.metric_name})</option>`).join('');
      if (data.services.length) await loadReport(svcSelect.value);
    }

    async function loadReport(serviceId) {
      const res = await fetch(`/api/services/${serviceId}/report`);
      const r = await res.json();
      document.getElementById('kpi-latest').textContent = `${r.analysis.latest} ${r.unit}`;
      document.getElementById('kpi-anom').textContent = `${r.analysis.mad_anomalies.length} / ${r.analysis.ewma.anomalies.length}`;
      document.getElementById('kpi-burn').textContent = `${r.slo.recent_burn_rate}x`;
      document.getElementById('kpi-sev').textContent = r.slo.severity.toUpperCase();
      document.getElementById('shifts-pill').textContent = `CUSUM Shifts: ${r.analysis.cusum_changepoints.length}`;
      renderChart(r);
    }

    function renderChart(r) {
      const vals = r.values;
      const ucl = r.analysis.ewma.ucl;
      const lcl = r.analysis.ewma.lcl;
      const fc = r.analysis.forecast.forecast;
      const all = [...vals, ...ucl, ...lcl, ...fc];
      const minV = Math.min(...all) * 0.92;
      const maxV = Math.max(...all) * 1.08 || 1;
      const totalPts = vals.length + fc.length;
      const sx = (i) => 24 + (i / Math.max(1, totalPts - 1)) * 852;
      const sy = (v) => 216 - ((v - minV) / (maxV - minV || 1)) * 192;

      const line = (arr, offset = 0) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'} ${sx(i + offset).toFixed(1)} ${sy(v).toFixed(1)}`).join(' ');
      const anomDots = r.analysis.mad_anomalies.map(a => `<circle cx="${sx(a.index)}" cy="${sy(a.value)}" r="5" fill="#f43f5e" stroke="#fff" stroke-width="1.5" />`).join('');

      chart.innerHTML = `
        <path d="${line(ucl)}" fill="none" stroke="rgba(168,85,247,0.45)" stroke-dasharray="4 4" stroke-width="1.5"/>
        <path d="${line(lcl)}" fill="none" stroke="rgba(168,85,247,0.45)" stroke-dasharray="4 4" stroke-width="1.5"/>
        <path d="${line(vals)}" fill="none" stroke="#38bdf8" stroke-width="2.4"/>
        <path d="${line([vals[vals.length - 1], ...fc], vals.length - 1)}" fill="none" stroke="#22c55e" stroke-dasharray="5 3" stroke-width="2.2"/>
        ${anomDots}
      `;
    }

    svcSelect.addEventListener('change', () => loadReport(svcSelect.value));
    document.getElementById('inject-btn').addEventListener('click', async () => {
      const v = parseFloat(document.getElementById('inject-val').value);
      if (Number.isNaN(v)) return;
      await fetch('/api/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ service_id: svcSelect.value, value: v, error_rate: v > 100 ? 0.01 : 0.0005 })
      });
      document.getElementById('inject-val').value = '';
      await loadReport(svcSelect.value);
    });
    loadServices();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
