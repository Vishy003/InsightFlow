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

INFERENCE_COLUMNS = REQUIRED_COLUMNS - {"label"}


def validate_schema(frame: pd.DataFrame, require_label: bool = True) -> None:
    required = REQUIRED_COLUMNS if require_label else INFERENCE_COLUMNS
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def detect_quality_issues(frame: pd.DataFrame) -> dict:
    validate_schema(frame, require_label="label" in frame.columns)
    age = pd.to_numeric(frame["age"], errors="coerce")
    spend = pd.to_numeric(frame["monthly_spend"], errors="coerce")
    tickets = pd.to_numeric(frame["support_tickets"], errors="coerce")
    tenure = pd.to_numeric(frame["account_tenure_months"], errors="coerce")
    return {
        "row_count": int(len(frame)),
        "duplicate_record_ids": int(frame.duplicated(subset=["record_id"]).sum()),
        "missing_percent_by_column": ((frame.isna().mean() * 100).round(2)).to_dict(),
        "negative_spend_rows": int((spend < 0).sum()),
        "invalid_age_rows": int(((age < 18) | (age > 100) | age.isna()).sum()),
        "invalid_ticket_rows": int(((tickets < 0) | tickets.isna()).sum()),
        "invalid_tenure_rows": int(((tenure < 1) | tenure.isna()).sum()),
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
    if report["invalid_age_rows"] > 0:
        raise ValueError("Invalid age values detected.")
    if report["invalid_ticket_rows"] > 0:
        raise ValueError("Invalid support ticket values detected.")
    if report["invalid_tenure_rows"] > 0:
        raise ValueError("Invalid account tenure values detected.")
