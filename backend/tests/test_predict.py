"""Tests for model persistence, schema generation, /predict endpoint, 20-row consistency, reload, and security."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.detect import detect_dataset_and_problem, load_and_validate_csv
from app.services.predict import (
    InvalidJobIdError,
    compute_file_hmac,
    get_or_create_server_secret,
    validate_job_uuid,
)
from app.services.preprocess import split_and_preprocess
from app.services.train import train_and_select_best


def _poll_until_done(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.2)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_persisted_artifacts_and_schema_for_both_samples(
    client: TestClient,
    sample_data_dir: Path,
) -> None:
    jobs_dir = client.app.state.settings.jobs_dir  # type: ignore[attr-defined]

    # 1. Classification sample (Iris)
    iris_bytes = (sample_data_dir / "iris_classification.csv").read_bytes()
    r_iris = client.post("/api/jobs", files={"file": ("iris_classification.csv", iris_bytes, "text/csv")})
    assert r_iris.status_code == 202
    iris_id = r_iris.json()["job_id"]
    iris_done = _poll_until_done(client, iris_id)
    assert iris_done["status"] == "done"

    iris_dir = jobs_dir / iris_id
    assert (iris_dir / "model.joblib").exists()
    assert (iris_dir / "schema.json").exists()
    assert (iris_dir / "result.json").exists()
    assert (iris_dir / "meta.json").exists()

    iris_res = iris_done["result"]
    assert iris_res["predict_available"] is True
    assert iris_res["schema"]["problem_type"] == "classification"
    assert iris_res["schema"]["target_column"] == "species"
    assert iris_res["schema"]["classes"] == ["setosa", "versicolor", "virginica"]
    assert [f["name"] for f in iris_res["schema"]["features"]] == [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    assert client.get(f"/api/jobs/{iris_id}/schema").json() == iris_res["schema"]

    # 2. Regression sample (Diabetes)
    diab_bytes = (sample_data_dir / "diabetes_regression.csv").read_bytes()
    r_diab = client.post("/api/jobs", files={"file": ("diabetes_regression.csv", diab_bytes, "text/csv")})
    assert r_diab.status_code == 202
    diab_id = r_diab.json()["job_id"]
    diab_done = _poll_until_done(client, diab_id)
    assert diab_done["status"] == "done"

    diab_dir = jobs_dir / diab_id
    assert (diab_dir / "model.joblib").exists()
    assert (diab_dir / "schema.json").exists()
    assert (diab_dir / "result.json").exists()
    diab_res = diab_done["result"]
    assert diab_res["predict_available"] is True
    assert diab_res["schema"]["problem_type"] == "regression"
    assert diab_res["schema"]["target_column"] == "disease_progression"
    assert "disease_progression" not in [f["name"] for f in diab_res["schema"]["features"]]


def test_predict_validation_missing_unseen_and_outputs(client: TestClient) -> None:
    rng = np.random.default_rng(123)
    n = 90
    cities = [f"city_{i % 6}" for i in range(n)]
    ages = rng.normal(35.0, 10.0, size=n)
    ages[0] = np.nan  # makes Age nullable=True
    ages[1] = np.nan
    active = [bool(i % 2 == 0) for i in range(n)]
    id_col = np.arange(1, n + 1)  # dropped as ID
    target = np.where((ages > 34) | (np.array(active)), "yes", "no")

    df = pd.DataFrame(
        {
            "row_id": id_col,
            "Age": ages,
            "City": cities,
            "Active": active,
            "Outcome": target,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    r_create = client.post("/api/jobs", files={"file": ("mixed.csv", csv_bytes, "text/csv")})
    assert r_create.status_code == 202
    job_id = r_create.json()["job_id"]
    done = _poll_until_done(client, job_id)
    assert done["status"] == "done", done.get("error")

    schema = done["result"]["schema"]
    feature_names = [f["name"] for f in schema["features"]]
    assert feature_names == ["Age", "City", "Active"]
    age_feat = next(f for f in schema["features"] if f["name"] == "Age")
    city_feat = next(f for f in schema["features"] if f["name"] == "City")
    active_feat = next(f for f in schema["features"] if f["name"] == "Active")
    assert age_feat["nullable"] is True
    assert city_feat["nullable"] is False
    assert active_feat["type"] == "categorical"
    assert set(active_feat["categories"]) == {"true", "false"}

    # Valid classification predict with nullable Age=None and boolean string
    r_ok = client.post(
        f"/api/jobs/{job_id}/predict",
        json={"values": {"Age": None, "City": "city_0", "Active": "true"}},
    )
    assert r_ok.status_code == 200
    pred_body = r_ok.json()
    assert pred_body["problem_type"] == "classification"
    assert pred_body["prediction"] in ("yes", "no")
    assert 0.0 <= pred_body["confidence"] <= 1.0
    assert abs(sum(p["p"] for p in pred_body["probabilities"]) - 1.0) < 1e-3
    assert pred_body["warnings"] == []

    # Unseen category -> accepted with warning, no crash
    r_unseen = client.post(
        f"/api/jobs/{job_id}/predict",
        json={"values": {"Age": 40, "City": "Atlantis", "Active": False}},
    )
    assert r_unseen.status_code == 200
    assert any("Atlantis" in w for w in r_unseen.json()["warnings"])

    # Missing required field (City) -> 422
    r_missing_req = client.post(
        f"/api/jobs/{job_id}/predict",
        json={"values": {"Age": 40, "City": None, "Active": "true"}},
    )
    assert r_missing_req.status_code == 422
    assert "City" in r_missing_req.json()["errors"]

    # Invalid numeric value -> 422
    r_bad_num = client.post(
        f"/api/jobs/{job_id}/predict",
        json={"values": {"Age": "abc", "City": "city_1", "Active": "true"}},
    )
    assert r_bad_num.status_code == 422
    assert r_bad_num.json()["errors"]["Age"] == "Enter a number"

    # Unknown field -> 422
    r_unknown = client.post(
        f"/api/jobs/{job_id}/predict",
        json={"values": {"Age": 30, "City": "city_1", "Active": "true", "Hack": 1}},
    )
    assert r_unknown.status_code == 422
    assert "Hack" in r_unknown.json()["errors"]


def test_consistency_20_random_test_rows_classification_and_regression(
    client: TestClient,
    sample_data_dir: Path,
) -> None:
    jobs_dir = client.app.state.settings.jobs_dir  # type: ignore[attr-defined]

    for csv_name in ("iris_classification.csv", "diabetes_regression.csv"):
        csv_path = sample_data_dir / csv_name
        df = load_and_validate_csv(csv_path)
        detection = detect_dataset_and_problem(df)
        prepared = split_and_preprocess(
            detection.dataframe,
            target_column=detection.target_column,
            problem_type=detection.problem_type,
            initial_dropped_columns=detection.dropped_columns,
        )
        summary = train_and_select_best(
            prepared,
            problem_type=detection.problem_type,
            total_rows=len(detection.dataframe),
        )

        # Also run full HTTP job for the same CSV
        create_resp = client.post("/api/jobs", files={"file": (csv_name, csv_path.read_bytes(), "text/csv")})
        assert create_resp.status_code == 202
        job_id = create_resp.json()["job_id"]
        done = _poll_until_done(client, job_id)
        assert done["status"] == "done"

        saved_pipeline = joblib.load(jobs_dir / job_id / "model.joblib")
        rng = np.random.default_rng(42)
        n_test = len(prepared.X_test_raw)
        sample_indices = rng.choice(n_test, size=min(20, n_test), replace=False)

        for idx in sample_indices:
            raw_row_df = prepared.X_test_raw.iloc[[int(idx)]]
            values_dict = {
                col: (None if pd.isna(val) else val.item() if hasattr(val, "item") else val)
                for col, val in raw_row_df.iloc[0].to_dict().items()
            }

            api_resp = client.post(f"/api/jobs/{job_id}/predict", json={"values": values_dict})
            assert api_resp.status_code == 200, api_resp.text
            api_pred = api_resp.json()["prediction"]
            pipe_pred = saved_pipeline.predict(raw_row_df)[0]
            train_pred = summary.test_predictions[int(idx)]

            if detection.problem_type == "classification":
                assert str(api_pred) == str(pipe_pred) == str(train_pred)
            else:
                assert float(api_pred) == pytest.approx(float(pipe_pred), rel=1e-5, abs=1e-5)
                assert float(api_pred) == pytest.approx(float(train_pred), rel=1e-5, abs=1e-5)


def test_reload_cache_clear_and_version_mismatch_warning(
    tmp_path: Path,
    sample_data_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    jobs_dir = tmp_path / "jobs"
    settings = Settings(jobs_dir=jobs_dir, predict_rate_limit_per_minute=60)
    app1 = create_app(custom_settings=settings)
    iris_bytes = (sample_data_dir / "iris_classification.csv").read_bytes()

    with TestClient(app1) as c1:
        r = c1.post("/api/jobs", files={"file": ("iris_classification.csv", iris_bytes, "text/csv")})
        job_id = r.json()["job_id"]
        done = _poll_until_done(c1, job_id)
        assert done["status"] == "done"

        payload = {"values": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}}
        first_pred = c1.post(f"/api/jobs/{job_id}/predict", json=payload).json()

        # Clear in-memory LRU cache and re-predict
        c1.app.state.prediction_service.clear_cache()  # type: ignore[attr-defined]
        second_pred = c1.post(f"/api/jobs/{job_id}/predict", json=payload).json()
        assert second_pred == first_pred

    # Tamper meta versions (keeping valid HMAC) and spin up a brand new app instance
    meta_path = jobs_dir / job_id / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["versions"]["scikit-learn"] = "0.0.0-mismatch"
    secret = get_or_create_server_secret(jobs_dir)
    meta["model_hmac"] = compute_file_hmac(secret, jobs_dir / job_id / "model.joblib")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    app2 = create_app(custom_settings=settings)
    with caplog.at_level(logging.WARNING), TestClient(app2) as c2:
        third_pred = c2.post(f"/api/jobs/{job_id}/predict", json=payload)
        assert third_pred.status_code == 200
        assert third_pred.json() == first_pred
        assert any("Version mismatch" in rec.message for rec in caplog.records)


def test_security_traversal_expired_not_ready_and_rate_limit(
    tmp_path: Path,
    sample_data_dir: Path,
) -> None:
    jobs_dir = tmp_path / "jobs"
    settings = Settings(jobs_dir=jobs_dir, predict_rate_limit_per_minute=60)
    app = create_app(custom_settings=settings)

    with TestClient(app) as client:
        # 1. Invalid UUIDs and traversal attempts
        for bad_id in ("not-a-uuid", "..secret", "00000000-0000-0000-0000-000000000000"):
            r_get = client.get(f"/api/jobs/{bad_id}")
            assert r_get.status_code == 404
            assert r_get.json()["code"] == "JOB_NOT_FOUND"
            r_pred = client.post(f"/api/jobs/{bad_id}/predict", json={"values": {}})
            assert r_pred.status_code == 404
            assert r_pred.json()["code"] == "JOB_NOT_FOUND"

        for trav_id in ("../etc/passwd", "..%2F..%2Fsecret", "..%5C..%5Csecret"):
            assert client.get(f"/api/jobs/{trav_id}").status_code == 404
            assert client.post(f"/api/jobs/{trav_id}/predict", json={"values": {}}).status_code == 404
            with pytest.raises(InvalidJobIdError):
                validate_job_uuid(trav_id)

        # 2. Valid UUID4 that does not exist
        missing_uuid = str(uuid.uuid4())
        r_missing = client.post(f"/api/jobs/{missing_uuid}/predict", json={"values": {}})
        assert r_missing.status_code == 404
        assert r_missing.json()["code"] == "JOB_NOT_FOUND"

        # 3. Expired job returns 404 JOB_EXPIRED
        expired_uuid = str(uuid.uuid4())
        expired_dir = jobs_dir / expired_uuid
        expired_dir.mkdir(parents=True, exist_ok=True)
        old_epoch = time.time() - (26 * 3600)
        (expired_dir / "meta.json").write_text(
            json.dumps({"created_at_epoch": old_epoch}),
            encoding="utf-8",
        )
        os.utime(expired_dir, (old_epoch, old_epoch))
        r_exp = client.post(f"/api/jobs/{expired_uuid}/predict", json={"values": {}})
        assert r_exp.status_code == 404
        assert r_exp.json()["code"] == "JOB_EXPIRED"

        # 4. Job not ready -> 409 JOB_NOT_READY
        not_ready_uuid = str(uuid.uuid4())
        nr_dir = jobs_dir / not_ready_uuid
        nr_dir.mkdir(parents=True, exist_ok=True)
        (nr_dir / "meta.json").write_text(json.dumps({"created_at_epoch": time.time()}), encoding="utf-8")
        (nr_dir / "status.json").write_text(json.dumps({"status": "running", "progress": "..."}), encoding="utf-8")
        r_nr = client.post(f"/api/jobs/{not_ready_uuid}/predict", json={"values": {}})
        assert r_nr.status_code == 409
        assert r_nr.json()["code"] == "JOB_NOT_READY"

        # 5. Rate limit -> 429 on 4th /predict call
        app.state.predict_limiter.max_requests = 3  # type: ignore[attr-defined]
        app.state.predict_limiter._hits.clear()  # type: ignore[attr-defined]
        iris_bytes = (sample_data_dir / "iris_classification.csv").read_bytes()
        job_id = client.post("/api/jobs", files={"file": ("iris.csv", iris_bytes, "text/csv")}).json()["job_id"]
        done = _poll_until_done(client, job_id)
        assert done["status"] == "done"

        payload = {"values": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}}
        for _ in range(3):
            assert client.post(f"/api/jobs/{job_id}/predict", json=payload).status_code == 200
        r_limited = client.post(f"/api/jobs/{job_id}/predict", json=payload)
        assert r_limited.status_code == 429
        assert r_limited.json()["code"] == "RATE_LIMITED"
