from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from scripts.generate_demo_data import generate_customer_records
from src.bootstrap import run_pipeline


@pytest.fixture()
def configured_app(tmp_path: Path):
    raw_path = tmp_path / "data" / "raw.csv"
    raw_path.parent.mkdir(parents=True)
    generate_customer_records(rows=320, seed=7).to_csv(raw_path, index=False)
    settings = Settings(
        raw_path=raw_path,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
        database_path=tmp_path / "runtime" / "predictions.db",
        static_dir=Path(__file__).resolve().parents[1] / "app" / "static",
        auto_bootstrap=True,
    )
    application = create_app(settings)
    return application, settings


@pytest.fixture()
def client(configured_app):
    application, _ = configured_app
    with TestClient(application) as test_client:
        yield test_client


@pytest.fixture()
def customer_payload() -> dict:
    return {
        "record_id": "TEST1001",
        "age": 37,
        "monthly_spend": 145.5,
        "support_tickets": 4,
        "account_tenure_months": 18,
        "region": "West",
        "device_type": "mobile",
        "is_active": True,
    }
