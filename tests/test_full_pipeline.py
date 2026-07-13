from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.generate_demo_data import generate_customer_records
from src.bootstrap import run_pipeline
from src.debug_checks import assert_no_blocking_issues, detect_quality_issues, validate_schema
from src.prepare_data import prepare_features
from src.utils import load_csv, save_json


def test_full_pipeline_creates_holdout_artifacts(tmp_path) -> None:
    raw_path = tmp_path / "raw.csv"
    generate_customer_records(400, seed=11).to_csv(raw_path, index=False)
    report = run_pipeline(raw_path, tmp_path / "processed", tmp_path / "models", tmp_path / "results")
    assert report["manifest"]["training_rows"] == 300
    assert report["manifest"]["holdout_rows"] == 100
    assert report["metrics"]["evaluation_rows"] == 100
    assert (tmp_path / "models" / "classifier.joblib").exists()
    assert (tmp_path / "results" / "confusion_matrix.png").exists()


def test_generator_is_deterministic() -> None:
    first = generate_customer_records(20, seed=4)
    second = generate_customer_records(20, seed=4)
    pd.testing.assert_frame_equal(first, second)


def test_quality_checks_cover_blocking_conditions() -> None:
    frame = generate_customer_records(10)
    frame.loc[1, "record_id"] = frame.loc[0, "record_id"]
    frame.loc[2, "age"] = 10
    frame.loc[3, "support_tickets"] = -1
    frame.loc[4, "account_tenure_months"] = 0
    frame.loc[5, "is_active"] = "maybe"
    report = detect_quality_issues(frame)
    assert report["duplicate_record_ids"] == 1
    assert report["invalid_age_rows"] == 1
    assert report["invalid_ticket_rows"] == 1
    assert report["invalid_tenure_rows"] == 1
    assert report["invalid_activity_values"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        assert_no_blocking_issues(report)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("monthly_spend", -1, "Negative spend"),
        ("is_active", "invalid", "Invalid is_active"),
        ("age", 5, "Invalid age"),
        ("support_tickets", -2, "Invalid support"),
        ("account_tenure_months", 0, "Invalid account"),
    ],
)
def test_each_blocking_quality_error(field, value, message) -> None:
    frame = generate_customer_records(12)
    frame.loc[0, field] = value
    with pytest.raises(ValueError, match=message):
        assert_no_blocking_issues(detect_quality_issues(frame))


def test_inference_feature_preparation_does_not_require_label() -> None:
    frame = generate_customer_records(5).drop(columns=["label"])
    prepared = prepare_features(frame, require_label=False)
    assert "spend_per_month" in prepared
    assert "label" not in prepared


def test_schema_and_json_utilities(tmp_path) -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(pd.DataFrame([{"record_id": "A"}]))
    path = tmp_path / "nested" / "payload.json"
    save_json({"ok": True}, path)
    assert json.loads(path.read_text()) == {"ok": True}
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame([{"a": 1}]).to_csv(csv_path, index=False)
    assert load_csv(csv_path).iloc[0]["a"] == 1
