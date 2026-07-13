from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def main(requests: int = 300) -> dict:
    payload = {
        "record_id": "BENCHMARK",
        "age": 38,
        "monthly_spend": 129.5,
        "support_tickets": 4,
        "account_tenure_months": 20,
        "region": "West",
        "device_type": "mobile",
        "is_active": True,
    }
    latencies = []
    with TestClient(app) as client:
        client.get("/api/health").raise_for_status()
        started = time.perf_counter()
        for index in range(requests):
            response = client.post(
                "/api/predict", json={**payload, "record_id": f"BENCH{index:04d}"}
            )
            response.raise_for_status()
            latencies.append(response.elapsed.total_seconds() * 1000)
        duration = time.perf_counter() - started

    report = {
        "requests": requests,
        "successful_requests": requests,
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "p95_latency_ms": round(percentile(latencies, 0.95), 2),
        "throughput_requests_per_second": round(requests / duration, 2),
    }
    output = Path("results/benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)
    return report


if __name__ == "__main__":
    main()
