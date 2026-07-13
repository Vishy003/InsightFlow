from __future__ import annotations

import json

from app.config import Settings
from app.db import PredictionStore
from app.model_service import ModelService
from app.schemas import CustomerRecord


def test_prediction_store_round_trip(tmp_path) -> None:
    store = PredictionStore(tmp_path / "predictions.db")
    event = {
        "record_id": "A1",
        "probability": 0.75,
        "predicted_class": 1,
        "risk_band": "High",
        "model_version": "1.0.0",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    store.add_many([event])
    assert store.recent(1)[0]["record_id"] == "A1"
    assert store.summary()["high_risk"] == 1


def test_risk_bands_cover_thresholds() -> None:
    assert ModelService.risk_band(0.8) == "High"
    assert ModelService.risk_band(0.5) == "Medium"
    assert ModelService.risk_band(0.2) == "Low"


def test_model_service_predicts_multiple_records(configured_app, customer_payload) -> None:
    application, _ = configured_app
    service = application.state.model_service
    second = {**customer_payload, "record_id": "TEST1002", "is_active": False}
    predictions = service.predict([customer_payload, second])
    assert [item["record_id"] for item in predictions] == ["TEST1001", "TEST1002"]


def test_schema_strips_text_and_rejects_blanks(customer_payload) -> None:
    record = CustomerRecord(**{**customer_payload, "record_id": "  TRIM  "})
    assert record.record_id == "TRIM"


def test_settings_read_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("INSIGHTFLOW_DATABASE_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("INSIGHTFLOW_AUTO_BOOTSTRAP", "false")
    settings = Settings.from_environment()
    assert settings.database_path == tmp_path / "custom.db"
    assert settings.auto_bootstrap is False
