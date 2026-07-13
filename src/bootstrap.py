from __future__ import annotations

from pathlib import Path

from .debug_checks import assert_no_blocking_issues, detect_quality_issues, validate_schema
from .evaluate import evaluate_model
from .prepare_data import prepare_features
from .train import train_model
from .utils import ensure_dir, load_csv, save_json


def run_pipeline(
    raw_path: str | Path,
    processed_dir: str | Path,
    models_dir: str | Path,
    results_dir: str | Path,
) -> dict:
    raw = load_csv(raw_path)
    validate_schema(raw)
    quality = detect_quality_issues(raw)
    assert_no_blocking_issues(quality)

    processed_dir = ensure_dir(processed_dir)
    prepared = prepare_features(raw)
    prepared.to_csv(processed_dir / "customer_records_processed.csv", index=False)
    save_json(quality, processed_dir / "data_quality_report.json")

    manifest = train_model(prepared, models_dir)
    metrics = evaluate_model(models_dir, results_dir)
    return {"quality": quality, "manifest": manifest, "metrics": metrics}
