from __future__ import annotations


def test_dashboard_and_health_are_connected(client) -> None:
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "InsightFlow" in dashboard.text
    assert "/static/app.js" in dashboard.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "healthy",
        "model_version": "1.0.0",
        "database": "connected",
    }


def test_model_metrics_use_holdout_data(client) -> None:
    response = client.get("/api/model/metrics")
    assert response.status_code == 200
    metrics = response.json()
    assert metrics["evaluation_rows"] == 80
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["accuracy"] <= 1


def test_single_prediction_persists_to_history(client, customer_payload) -> None:
    response = client.post("/api/predict", json=customer_payload)
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["record_id"] == customer_payload["record_id"]
    assert 0 <= prediction["probability"] <= 1
    assert prediction["risk_band"] in {"Low", "Medium", "High"}

    history = client.get("/api/predictions?limit=1").json()["predictions"]
    assert history[0]["record_id"] == customer_payload["record_id"]
    summary = client.get("/api/predictions/summary").json()
    assert summary["total"] == 1


def test_batch_prediction_processes_multiple_records(client, customer_payload) -> None:
    records = []
    for index in range(3):
        record = {**customer_payload, "record_id": f"BATCH{index}"}
        records.append(record)
    response = client.post("/api/predict/batch", json={"records": records})
    assert response.status_code == 200
    assert response.json()["processed"] == 3
    assert len(response.json()["predictions"]) == 3
    assert client.get("/api/predictions/summary").json()["total"] == 3


def test_request_validation_rejects_invalid_customer(client, customer_payload) -> None:
    invalid = {**customer_payload, "age": 12}
    response = client.post("/api/predict", json=invalid)
    assert response.status_code == 422


def test_data_quality_reports_clean_and_invalid_batches(client, customer_payload) -> None:
    clean = client.post("/api/data/quality", json=[customer_payload])
    assert clean.status_code == 200
    assert clean.json()["blocking_issues"] == 0

    invalid = {**customer_payload, "monthly_spend": -10}
    quality = client.post("/api/data/quality", json=[invalid])
    assert quality.status_code == 200
    assert quality.json()["blocking_issues"] == 1


def test_data_quality_rejects_empty_or_missing_schema(client) -> None:
    assert client.post("/api/data/quality", json=[]).status_code == 422
    response = client.post("/api/data/quality", json=[{"record_id": "A"}])
    assert response.status_code == 422
    assert "Missing required columns" in response.json()["detail"]


def test_history_limit_is_validated(client) -> None:
    assert client.get("/api/predictions?limit=0").status_code == 422
