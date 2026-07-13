from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings
from app.db import PredictionStore
from app.model_service import ModelService
from app.schemas import BatchPredictionRequest, BatchPredictionResponse, CustomerRecord, PredictionResponse
from src.bootstrap import run_pipeline
from src.debug_checks import detect_quality_issues, validate_schema


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_environment()
    if settings.auto_bootstrap and not (settings.models_dir / "classifier.joblib").exists():
        if not settings.raw_path.exists():
            raise RuntimeError(f"Raw data not found at {settings.raw_path}")
        run_pipeline(
            settings.raw_path,
            settings.processed_dir,
            settings.models_dir,
            settings.results_dir,
        )

    app = FastAPI(
        title="InsightFlow API",
        version="1.0.0",
        description="Customer risk intelligence with validated ML inference and persistent history.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.model_service = ModelService(settings.models_dir)
    app.state.store = PredictionStore(settings.database_path)
    app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(settings.static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "healthy",
            "model_version": app.state.model_service.manifest["model_version"],
            "database": "connected",
        }

    @app.get("/api/model/metrics")
    def model_metrics() -> dict:
        path = settings.results_dir / "metrics.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Model metrics are unavailable")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(record: CustomerRecord) -> dict:
        prediction = app.state.model_service.predict([record.model_dump()])[0]
        app.state.store.add_many([{**prediction, "created_at": prediction["created_at"].isoformat()}])
        return prediction

    @app.post("/api/predict/batch", response_model=BatchPredictionResponse)
    def predict_batch(payload: BatchPredictionRequest) -> dict:
        predictions = app.state.model_service.predict(
            [record.model_dump() for record in payload.records]
        )
        app.state.store.add_many(
            [{**item, "created_at": item["created_at"].isoformat()} for item in predictions]
        )
        return {"predictions": predictions, "processed": len(predictions)}

    @app.post("/api/data/quality")
    def data_quality(records: list[dict[str, Any]]) -> dict:
        if not records:
            raise HTTPException(status_code=422, detail="At least one record is required")
        frame = pd.DataFrame(records)
        try:
            validate_schema(frame, require_label=False)
            report = detect_quality_issues(frame)
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        blocking = sum(
            int(report[key])
            for key in (
                "duplicate_record_ids",
                "negative_spend_rows",
                "invalid_age_rows",
                "invalid_ticket_rows",
                "invalid_tenure_rows",
                "invalid_activity_values",
            )
        )
        return {"report": report, "blocking_issues": blocking}

    @app.get("/api/predictions")
    def prediction_history(limit: int = Query(default=20, ge=1, le=100)) -> dict:
        return {"predictions": app.state.store.recent(limit)}

    @app.get("/api/predictions/summary")
    def prediction_summary() -> dict:
        return app.state.store.summary()

    return app


app = create_app()
