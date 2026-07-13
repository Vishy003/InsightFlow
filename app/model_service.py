from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from src.prepare_data import prepare_features
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES


class ModelService:
    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.model = joblib.load(self.models_dir / "classifier.joblib")
        self.manifest = json.loads((self.models_dir / "manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def risk_band(probability: float) -> str:
        if probability >= 0.7:
            return "High"
        if probability >= 0.4:
            return "Medium"
        return "Low"

    def predict(self, records: list[dict]) -> list[dict]:
        frame = pd.DataFrame(records)
        prepared = prepare_features(frame, require_label=False)
        features = prepared[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        probabilities = self.model.predict_proba(features)[:, 1]
        classes = self.model.predict(features)
        created_at = datetime.now(UTC)
        return [
            {
                "record_id": record_id,
                "probability": round(float(probability), 4),
                "predicted_class": int(predicted_class),
                "risk_band": self.risk_band(float(probability)),
                "model_version": self.manifest["model_version"],
                "created_at": created_at,
            }
            for record_id, probability, predicted_class in zip(
                prepared["record_id"], probabilities, classes, strict=True
            )
        ]
