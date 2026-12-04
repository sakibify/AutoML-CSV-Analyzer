"""Unit tests for target detection, problem type rules, ID removal, and row capping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.detect import DatasetValidationError, detect_dataset_and_problem, sanitize_filename


def test_binary_string_classification() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, 81),
            "Age": rng.normal(35, 10, size=80),
            "Fare": rng.uniform(10, 100, size=80),
            "Survived": np.where(rng.random(80) > 0.5, "yes", "no"),
        }
    )
    res = detect_dataset_and_problem(df)
    assert res.problem_type == "classification"
    assert res.target_column == "Survived"
    assert "PassengerId" in res.dropped_columns
    assert "classification" in res.reasoning.lower()


def test_multiclass_classification_and_known_target_middle_col() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "f1": rng.normal(size=120),
            "label": rng.choice(["cat", "dog", "bird"], size=120),
            "f2": rng.normal(size=120),
        }
    )
    res = detect_dataset_and_problem(df)
    assert res.target_column == "label"
    assert res.problem_type == "classification"


def test_numeric_coded_classes_detected_as_classification() -> None:
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=200),
            "x2": rng.normal(size=200),
            "target": rng.choice([0, 1, 2, 3], size=200),  # 4 unique ints / 200 rows = 2% < 5%
        }
    )
    res = detect_dataset_and_problem(df)
    assert res.problem_type == "classification"
    assert "4 unique integer values" in res.reasoning


def test_continuous_numeric_detected_as_regression() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=100)
    df = pd.DataFrame(
        {
            "sqft": x * 400 + 1800,
            "rooms": rng.integers(2, 6, size=100),
            "price": x * 55_000 + 250_000 + rng.normal(0, 5000, size=100),
        }
    )
    res = detect_dataset_and_problem(df)
    assert res.problem_type == "regression"
    assert res.target_column == "price"
    assert "sqft" not in res.dropped_columns


def test_missing_target_rows_are_dropped() -> None:
    rng = np.random.default_rng(4)
    targets: list[float | None] = [float(i % 2) for i in range(60)]
    targets[0] = None
    targets[5] = np.nan
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=60),
            "x2": rng.normal(size=60),
            "y": targets,
        }
    )
    res = detect_dataset_and_problem(df)
    assert len(res.dataframe) == 58
    assert res.problem_type == "classification"
    assert any("Dropped 2 row(s)" in note for note in res.report_notes)


def test_large_dataset_sampling_cap() -> None:
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=120),
            "y": rng.normal(size=120),
        }
    )
    res = detect_dataset_and_problem(df, max_rows_sample=80)
    assert len(res.dataframe) == 80
    assert any("sample of 80 rows" in w for w in res.warnings)


def test_sanitize_filename_rejects_non_csv() -> None:
    assert sanitize_filename("../../my file!(1).CSV") == "my_file_1_.CSV"
    with pytest.raises(DatasetValidationError):
        sanitize_filename("malicious.exe")
