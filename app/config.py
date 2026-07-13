from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    raw_path: Path = PROJECT_ROOT / "data" / "raw" / "customer_records.csv"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "models"
    results_dir: Path = PROJECT_ROOT / "results"
    database_path: Path = PROJECT_ROOT / "runtime" / "predictions.db"
    static_dir: Path = PROJECT_ROOT / "app" / "static"
    auto_bootstrap: bool = True

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            raw_path=Path(os.getenv("INSIGHTFLOW_RAW_PATH", cls.raw_path)),
            processed_dir=Path(os.getenv("INSIGHTFLOW_PROCESSED_DIR", cls.processed_dir)),
            models_dir=Path(os.getenv("INSIGHTFLOW_MODELS_DIR", cls.models_dir)),
            results_dir=Path(os.getenv("INSIGHTFLOW_RESULTS_DIR", cls.results_dir)),
            database_path=Path(os.getenv("INSIGHTFLOW_DATABASE_PATH", cls.database_path)),
            static_dir=Path(os.getenv("INSIGHTFLOW_STATIC_DIR", cls.static_dir)),
            auto_bootstrap=os.getenv("INSIGHTFLOW_AUTO_BOOTSTRAP", "true").lower() == "true",
        )
