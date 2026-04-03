from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from debug_checks import assert_no_blocking_issues, detect_quality_issues, validate_schema
from prepare_data import prepare_features
from train import build_pipeline, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": "R1",
                "age": 30,
                "monthly_spend": 120,
                "support_tickets": 1,
                "account_tenure_months": 12,
                "region": "West",
                "device_type": "mobile",
                "is_active": "true",
                "label": 1,
            },
            {
                "record_id": "R2",
                "age": 41,
                "monthly_spend": 60,
                "support_tickets": 5,
                "account_tenure_months": 10,
                "region": "East",
                "device_type": "desktop",
                "is_active": "false",
                "label": 0,
            },
        ]
    )


def test_validate_schema_raises_for_missing_columns() -> None:
    frame = pd.DataFrame([{"record_id": "R1"}])
    try:
        validate_schema(frame)
    except ValueError as exc:
        assert "Missing required columns" in str(exc)
    else:
        raise AssertionError("Expected schema validation failure")


def test_detect_quality_issues_reports_counts() -> None:
    frame = sample_frame()
    report = detect_quality_issues(frame)
    assert report["row_count"] == 2
    assert report["duplicate_record_ids"] == 0


def test_blocking_issue_detection_raises_on_negative_spend() -> None:
    frame = sample_frame()
    frame.loc[0, "monthly_spend"] = -5
    report = detect_quality_issues(frame)
    try:
        assert_no_blocking_issues(report)
    except ValueError as exc:
        assert "Negative spend" in str(exc)
    else:
        raise AssertionError("Expected blocking issue failure")


def test_prepare_features_creates_engineered_columns() -> None:
    prepared = prepare_features(sample_frame())
    assert "spend_per_month" in prepared.columns
    assert "high_support_flag" in prepared.columns


def test_build_pipeline_returns_trainable_object() -> None:
    pipeline = build_pipeline()
    assert hasattr(pipeline, "fit")


def test_feature_lists_are_populated() -> None:
    assert len(NUMERIC_FEATURES) > 0
    assert len(CATEGORICAL_FEATURES) > 0


def test_prepare_features_maps_boolean_activity_values() -> None:
    prepared = prepare_features(sample_frame())
    assert set(prepared["is_active"].tolist()) == {0, 1}
