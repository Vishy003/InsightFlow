from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = {
    "record_id",
    "age",
    "monthly_spend",
    "support_tickets",
    "account_tenure_months",
    "region",
    "device_type",
    "is_active",
    "label",
}


def validate_schema(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def detect_quality_issues(frame: pd.DataFrame) -> dict:
    return {
        "row_count": int(len(frame)),
        "duplicate_record_ids": int(frame.duplicated(subset=["record_id"]).sum()),
        "missing_percent_by_column": ((frame.isna().mean() * 100).round(2)).to_dict(),
        "negative_spend_rows": int((pd.to_numeric(frame["monthly_spend"], errors="coerce") < 0).sum()),
        "invalid_activity_values": int(
            (~frame["is_active"].astype(str).str.lower().isin(["0", "1", "true", "false"])).sum()
        ),
    }


def assert_no_blocking_issues(report: dict) -> None:
    if report["duplicate_record_ids"] > 0:
        raise ValueError("Duplicate record IDs detected.")
    if report["negative_spend_rows"] > 0:
        raise ValueError("Negative spend values detected.")
    if report["invalid_activity_values"] > 0:
        raise ValueError("Invalid is_active values detected.")
