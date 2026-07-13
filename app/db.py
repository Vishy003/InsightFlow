from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


class PredictionStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        record_id TEXT NOT NULL,
                        probability REAL NOT NULL,
                        predicted_class INTEGER NOT NULL,
                        risk_band TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def add_many(self, predictions: list[dict]) -> None:
        with closing(self.connect()) as connection:
            with connection:
                connection.executemany(
                    """
                    INSERT INTO predictions
                    (record_id, probability, predicted_class, risk_band, model_version, created_at)
                    VALUES (:record_id, :probability, :predicted_class, :risk_band, :model_version, :created_at)
                    """,
                    predictions,
                )

    def recent(self, limit: int = 20) -> list[dict]:
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> dict:
        with closing(self.connect()) as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(AVG(probability), 0) AS average_probability,
                       COALESCE(SUM(CASE WHEN risk_band = 'High' THEN 1 ELSE 0 END), 0) AS high_risk
                FROM predictions
                """
            ).fetchone()
        return dict(row)
