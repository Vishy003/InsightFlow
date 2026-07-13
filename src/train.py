from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .utils import ensure_dir, load_csv, save_json
except ImportError:  # pragma: no cover
    from utils import ensure_dir, load_csv, save_json


NUMERIC_FEATURES = [
    "age",
    "monthly_spend",
    "support_tickets",
    "account_tenure_months",
    "is_active",
    "spend_per_month",
    "high_support_flag",
]
CATEGORICAL_FEATURES = ["region", "device_type"]
MODEL_VERSION = "1.0.0"


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_model(data: pd.DataFrame, models_dir: str | Path, random_state: int = 42) -> dict:
    models_dir = ensure_dir(models_dir)
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["label"]
    train_indices, test_indices = train_test_split(
        data.index, test_size=0.25, stratify=y, random_state=random_state
    )

    pipeline = build_pipeline()
    pipeline.fit(X.loc[train_indices], y.loc[train_indices])
    joblib.dump(pipeline, models_dir / "classifier.joblib")

    holdout = X.loc[test_indices].copy()
    holdout.insert(0, "record_id", data.loc[test_indices, "record_id"])
    holdout["label"] = y.loc[test_indices]
    holdout.to_csv(models_dir / "holdout_features.csv", index=False)

    manifest = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(UTC).isoformat(),
        "training_rows": int(len(train_indices)),
        "holdout_rows": int(len(test_indices)),
        "feature_count": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    save_json(manifest, models_dir / "manifest.json")
    return manifest


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Train backend classification pipeline.")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--models_dir", default="models")
    args = parser.parse_args()
    data = load_csv(Path(args.processed_dir) / "customer_records_processed.csv")
    train_model(data, args.models_dir)
    print(f"Training artifacts saved to: {args.models_dir}")


if __name__ == "__main__":
    main()  # pragma: no cover
