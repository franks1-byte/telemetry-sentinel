"""In-memory ring-buffer telemetry store with pre-seeded realistic service metrics."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class ServiceStream:
    service_id: str
    metric_name: str
    unit: str
    slo_target: float
    values: deque[float] = field(default_factory=lambda: deque(maxlen=120))
    error_rates: deque[float] = field(default_factory=lambda: deque(maxlen=120))


class TelemetryStore:
    def __init__(self) -> None:
        self._streams: dict[str, ServiceStream] = {}
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        # 1. checkout-api: steady latency ~42ms with 2 spikes + gradual climb
        checkout_vals = [
            round(41.0 + 3.2 * math.sin(i * 0.35) + (0.25 * i if i > 20 else 0.0), 2)
            for i in range(36)
        ]
        checkout_vals[14] = 118.4
        checkout_vals[29] = 136.8
        checkout_errs = [0.0005] * 30 + [0.0042, 0.0055, 0.0061, 0.0048, 0.0052, 0.0068]
        self._streams["checkout-api"] = ServiceStream(
            service_id="checkout-api",
            metric_name="p99_latency_ms",
            unit="ms",
            slo_target=0.999,
            values=deque(checkout_vals, maxlen=120),
            error_rates=deque(checkout_errs, maxlen=120),
        )

        # 2. auth-gateway: low latency with sustained regime shift at index 22
        auth_vals = [
            round((18.0 if i < 22 else 31.5) + 1.4 * math.cos(i * 0.4), 2)
            for i in range(36)
        ]
        auth_errs = [0.0003] * 36
        self._streams["auth-gateway"] = ServiceStream(
            service_id="auth-gateway",
            metric_name="p95_latency_ms",
            unit="ms",
            slo_target=0.9995,
            values=deque(auth_vals, maxlen=120),
            error_rates=deque(auth_errs, maxlen=120),
        )

        # 3. ml-inference-worker: GPU queue depth with periodic load wave & drop
        ml_vals = [
            round(120.0 + 18.0 * math.sin(i * 0.45), 2) for i in range(36)
        ]
        ml_vals[26] = 24.0
        ml_errs = [0.0012] * 32 + [0.014, 0.018, 0.016, 0.015]
        self._streams["ml-inference-worker"] = ServiceStream(
            service_id="ml-inference-worker",
            metric_name="tokens_per_sec",
            unit="tok/s",
            slo_target=0.995,
            values=deque(ml_vals, maxlen=120),
            error_rates=deque(ml_errs, maxlen=120),
        )

    def list_services(self) -> list[dict]:
        return [
            {
                "service_id": s.service_id,
                "metric_name": s.metric_name,
                "unit": s.unit,
                "slo_target": s.slo_target,
                "points_count": len(s.values),
                "latest_value": s.values[-1] if s.values else None,
            }
            for s in self._streams.values()
        ]

    def get_stream(self, service_id: str) -> ServiceStream | None:
        return self._streams.get(service_id)

    def ingest(
        self,
        service_id: str,
        value: float,
        error_rate: float = 0.0,
        metric_name: str = "custom_metric",
        unit: str = "units",
        slo_target: float = 0.999,
    ) -> ServiceStream:
        stream = self._streams.get(service_id)
        if stream is None:
            stream = ServiceStream(
                service_id=service_id,
                metric_name=metric_name,
                unit=unit,
                slo_target=slo_target,
            )
            self._streams[service_id] = stream
        stream.values.append(float(value))
        stream.error_rates.append(max(0.0, min(1.0, float(error_rate))))
        return stream
