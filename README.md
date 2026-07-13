# InsightFlow

InsightFlow is a full stack customer risk intelligence application built to demonstrate production style machine learning delivery. It connects a responsive browser dashboard to a FastAPI service, a validated scikit learn inference pipeline, and a persistent SQLite audit history.

This repository is an independent portfolio project inspired by structured data and classification work. It does not contain employer source code or private customer data.

## Verified results

The current build was trained and tested locally on the deterministic 1,200 record dataset committed to this repository.

| Measure | Verified result |
| --- | ---: |
| Training records | 900 |
| Untouched holdout records | 300 |
| Holdout accuracy | 76.67 percent |
| Holdout ROC AUC | 0.7517 |
| Automated tests | 30 passing |
| Python test coverage | 99.10 percent |
| Benchmark requests | 300 of 300 successful |
| Local p95 latency | 3.99 milliseconds |
| Local throughput | 261.43 requests per second |

Latency and throughput were measured with the local FastAPI test client and are recorded in `results/benchmark.json`. They are reproducible development measurements, not production load test claims.

## Architecture

```mermaid
flowchart LR
    B[Browser dashboard] -->|JSON over REST| A[FastAPI service]
    A --> V[Pydantic validation]
    V --> F[Feature engineering]
    F --> M[Scikit learn model]
    M --> A
    A --> D[(SQLite prediction history)]
    A --> B
```

## Product capabilities

* Live customer risk scoring with probability and Low, Medium, or High risk classification
* Batch CSV validation and scoring for up to 500 records
* Downloadable sample CSV with 12 ready to score customer records
* Data quality checks for schema, duplicates, missing values, invalid ranges, and activity values
* Persistent prediction history and aggregate risk summary in SQLite
* Model metrics generated only from the untouched holdout set
* Responsive frontend served by the same application origin as the API
* OpenAPI documentation at `/docs`
* Docker health checks and GitHub Actions coverage enforcement

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.bootstrap_demo
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the dashboard or `http://127.0.0.1:8000/docs` for the API documentation.

## Test and benchmark

```bash
python -m pytest tests --cov=app --cov=src --cov-report=term-missing --cov-fail-under=95
python -m scripts.benchmark_api
```

## Run with Docker

```bash
docker compose up --build
```

## API surface

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service, model, and database readiness |
| GET | `/api/model/metrics` | Holdout evaluation metrics |
| POST | `/api/predict` | Single record inference |
| POST | `/api/predict/batch` | Batch inference for up to 500 records |
| POST | `/api/data/quality` | Structured data quality report |
| GET | `/api/predictions` | Recent persisted predictions |
| GET | `/api/predictions/summary` | Aggregate prediction statistics |

## Repository structure

```text
app/                 FastAPI application, schemas, SQLite store, and frontend
src/                 Validation, feature engineering, training, and evaluation
scripts/             Dataset generation, bootstrap, and API benchmark
tests/               Pipeline, service, persistence, and API integration tests
data/raw/            Reproducible synthetic source dataset
.github/workflows/   Continuous integration
Dockerfile           Production container image
```
