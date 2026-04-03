from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import ensure_dir, load_csv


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train backend classification pipeline.")
    parser.add_argument("--processed_dir", default="data/processed")
    parser.add_argument("--models_dir", default="models")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    models_dir = ensure_dir(args.models_dir)

    data = load_csv(processed_dir / "customer_records_processed.csv")
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, models_dir / "classifier.joblib")
    X_test.assign(label=y_test.values).to_csv(models_dir / "holdout_features.csv", index=False)
    print(f"Training artifacts saved to: {models_dir}")


if __name__ == "__main__":
    main()
