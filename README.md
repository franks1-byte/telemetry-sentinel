# Telemetry Sentinel

A pure-Python **FastAPI** time-series anomaly detection, forecasting, and SLO error-budget intelligence API + live SVG dashboard configured for **Vercel Serverless Python**.

## Capabilities
- **Modified Z-Score (MAD) Detector**: Robust spike/drop detection immune to outlier masking, with automatic Z-score fallback on low-variance series.
- **EWMA Control Chart**: Exponentially weighted moving average with dynamic upper/lower control limits (`UCL` / `LCL`).
- **Two-Sided Tabular CUSUM**: Change-point detection for sustained upward or downward regime shifts.
- **Holt Double-Exponential Forecasting**: Trend-aware multi-step predictions with expanding 95% confidence intervals.
- **Multi-Window SLO Burn-Rate Calculator**: Computes overall/recent error budget burn rates, remaining budget %, time-to-exhaustion, and severity (`healthy`, `elevated_watch`, `high_ticket`, `critical_page`).
- **Interactive SVG Dashboard (`/`) & OpenAPI (`/docs`)**: Pre-seeded with `checkout-api`, `auth-gateway`, and `ml-inference-worker` streams plus live metric ingestion.

## Local Setup & Tests

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -v
uvicorn api.index:app --reload
```

## Vercel Deployment
Configured via `vercel.json` routing all paths to `api/index.py` using `@vercel/python`.
