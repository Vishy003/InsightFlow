from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from .debug_checks import assert_no_blocking_issues, detect_quality_issues, validate_schema
    from .utils import ensure_dir, load_csv, save_json
except ImportError:  # pragma: no cover
    from debug_checks import assert_no_blocking_issues, detect_quality_issues, validate_schema
    from utils import ensure_dir, load_csv, save_json


def prepare_features(frame: pd.DataFrame, require_label: bool = True) -> pd.DataFrame:
    validate_schema(frame, require_label=require_label)
    prepared = frame.copy()
    numeric_columns = ["age", "monthly_spend", "support_tickets", "account_tenure_months"]
    if require_label:
        numeric_columns.append("label")
    for column in numeric_columns:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")

    prepared["region"] = prepared["region"].fillna("Unknown").astype(str)
    prepared["device_type"] = prepared["device_type"].fillna("Unknown").astype(str)
    prepared["is_active"] = (
        prepared["is_active"]
        .astype(str)
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0})
    )
    prepared["spend_per_month"] = (
        prepared["monthly_spend"] / prepared["account_tenure_months"].replace(0, pd.NA)
    )
    prepared["high_support_flag"] = (prepared["support_tickets"] >= 4).astype(int)
    prepared = prepared.drop_duplicates(subset=["record_id"]).dropna()
    if require_label:
        prepared["label"] = prepared["label"].astype(int)
    prepared["is_active"] = prepared["is_active"].astype(int)
    return prepared.reset_index(drop=True)


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Prepare backend structured data for modeling.")
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--processed_dir", default="data/processed")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    processed_dir = ensure_dir(args.processed_dir)

    data = load_csv(raw_dir / "customer_records.csv")
    validate_schema(data)
    report = detect_quality_issues(data)
    assert_no_blocking_issues(report)

    prepared = prepare_features(data)
    prepared.to_csv(processed_dir / "customer_records_processed.csv", index=False)
    save_json(report, processed_dir / "data_quality_report.json")

    print(f"Processed data saved to: {processed_dir}")


if __name__ == "__main__":
    main()  # pragma: no cover
