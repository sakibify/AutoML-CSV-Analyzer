"""End-to-end API and background job tests on sample CSVs and error cases."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient


def _poll_until_done(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_upload_error_cases(client: TestClient) -> None:
    # 1. Empty file
    r_empty = client.post("/api/jobs", files={"file": ("empty.csv", b"", "text/csv")})
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # 2. Non-CSV file
    r_non_csv = client.post("/api/jobs", files={"file": ("notes.txt", b"a,b\n1,2\n", "text/plain")})
    assert r_non_csv.status_code == 400
    assert ".csv" in r_non_csv.json()["detail"].lower()

    # 3. One-column CSV
    one_col = ("only_col\n" + "\n".join(str(i) for i in range(40))).encode("utf-8")
    r_one_col = client.post("/api/jobs", files={"file": ("one_col.csv", one_col, "text/csv")})
    assert r_one_col.status_code == 400
    assert "at least 2 columns" in r_one_col.json()["detail"].lower()

    # 4. Fewer than 30 rows
    tiny_csv = ("a,b\n" + "\n".join(f"{i},{i * 2}" for i in range(10))).encode("utf-8")
    r_tiny = client.post("/api/jobs", files={"file": ("tiny.csv", tiny_csv, "text/csv")})
    assert r_tiny.status_code == 400
    assert "at least 30 rows" in r_tiny.json()["detail"].lower()

    # 5. File over the configured upload limit (fixture sets max_upload_mb=2)
    oversize_bytes = b"a,b\n" + (b"1234567890,0987654321\n" * 110_000)
    r_big = client.post("/api/jobs", files={"file": ("huge.csv", oversize_bytes, "text/csv")})
    assert r_big.status_code == 413
    assert "exceeds" in r_big.json()["detail"].lower()


def test_e2e_iris_classification_sample(client: TestClient, sample_data_dir: Path) -> None:
    iris_bytes = (sample_data_dir / "iris_classification.csv").read_bytes()
    create_resp = client.post(
        "/api/jobs",
        files={"file": ("iris_classification.csv", iris_bytes, "text/csv")},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    final_state = _poll_until_done(client, job_id)
    assert final_state["status"] == "done", final_state.get("error")

    result = final_state["result"]
    assert result["problem_type"] == "classification"
    assert result["target_column"] == "species"
    assert result["dataset_info"]["rows"] == 150
    assert result["best_model"]["metrics"]["accuracy"] >= 0.85
    assert result["best_model"]["metrics"]["f1"] >= 0.85
    assert len(result["leaderboard"]) >= 7
    assert len(result["feature_importance"]) >= 1
    assert result["confusion_matrix"] is not None
    assert len(result["confusion_matrix"]["labels"]) == 3


def test_e2e_diabetes_regression_sample(client: TestClient, sample_data_dir: Path) -> None:
    diabetes_bytes = (sample_data_dir / "diabetes_regression.csv").read_bytes()
    create_resp = client.post(
        "/api/jobs",
        files={"file": ("diabetes_regression.csv", diabetes_bytes, "text/csv")},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["job_id"]

    final_state = _poll_until_done(client, job_id)
    assert final_state["status"] == "done", final_state.get("error")

    result = final_state["result"]
    assert result["problem_type"] == "regression"
    assert result["target_column"] == "disease_progression"
    assert result["dataset_info"]["rows"] == 442
    assert result["best_model"]["metrics"]["r2"] > 0.25
    assert result["best_model"]["metrics"]["rmse"] > 0
    assert len(result["leaderboard"]) >= 8
    assert len(result["feature_importance"]) >= 1
    assert result["predictions_sample"] is not None
    assert len(result["predictions_sample"]) > 10


def test_expired_job_cleanup(client: TestClient) -> None:
    manager = client.app.state.job_manager  # type: ignore[attr-defined]
    stale_dir = manager.settings.jobs_dir / "stale-job-123"
    stale_dir.mkdir(parents=True, exist_ok=True)
    meta_file = stale_dir / "meta.json"
    old_epoch = time.time() - (26 * 3600)
    meta_file.write_text(f'{{"created_at_epoch": {old_epoch}}}', encoding="utf-8")
    os.utime(stale_dir, (old_epoch, old_epoch))

    removed = manager.cleanup_expired_jobs()
    assert removed == 1
    assert not stale_dir.exists()


def test_leakage_warning_and_macro_f1_option(client: TestClient) -> None:
    # Target equals an exact copy of a feature -> score == 1.0 (> 0.99) -> triggers leakage warning
    rows = ["feature_leak,noise,target"]
    for i in range(60):
        cls = i % 2
        rows.append(f"{cls * 10.0},{float(i) * 0.1},{cls}")
    csv_bytes = "\n".join(rows).encode("utf-8")

    create_resp = client.post(
        "/api/jobs",
        files={"file": ("leaked.csv", csv_bytes, "text/csv")},
        data={"f1_average": "macro"},
    )
    assert create_resp.status_code == 202
    final_state = _poll_until_done(client, create_resp.json()["job_id"])
    assert final_state["status"] == "done", final_state.get("error")
    warnings = final_state["result"]["warnings"]
    assert any("0.99" in w or "leakage" in w.lower() for w in warnings)

