"""Unit tests for leak-free preprocessing with missing values, categoricals, datetimes, and imbalance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.preprocess import split_and_preprocess


def test_preprocessing_handles_missing_categoricals_datetimes_and_imbalance() -> None:
    rng = np.random.default_rng(42)
    n = 120
    # Minority class = 6 / 120 = 5% (< 10%) -> triggers balanced class weights
    target = np.array(["majority"] * 114 + ["minority"] * 6)
    rng.shuffle(target)

    high_card_values = [f"city_{i % 25}" for i in range(n)]
    high_card_values[3] = None  # type: ignore[call-overload]

    low_card_values = [rng.choice(["basic", "pro", "enterprise"]) for _ in range(n)]
    low_card_values[1] = ""

    num_vals = rng.normal(50.0, 12.0, size=n)
    num_vals[0] = np.nan
    num_vals[2] = np.inf

    mostly_missing = [np.nan if i < 95 else 1.0 for i in range(n)]
    constant_col = ["same"] * n
    dates = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")

    df = pd.DataFrame(
        {
            "num_feature": num_vals,
            "plan": low_card_values,
            "city": high_card_values,
            "signup_date": dates,
            "mostly_null": mostly_missing,
            "const_col": constant_col,
            "churn": target,
        }
    )

    prepared = split_and_preprocess(
        df,
        target_column="churn",
        problem_type="classification",
    )

    assert prepared.X_train.shape[0] == 96
    assert prepared.X_test.shape[0] == 24
    assert np.all(np.isfinite(prepared.X_train))
    assert np.all(np.isfinite(prepared.X_test))
    assert "mostly_null" in prepared.dropped_columns
    assert "const_col" in prepared.dropped_columns
    assert "signup_date" not in prepared.dropped_columns
    schema_names = [f["name"] for f in prepared.schema["features"]]
    assert schema_names == ["num_feature", "plan", "city", "signup_date"]
    assert prepared.use_balanced_weights is True
    assert any("signup_date_month" in f or "signup_date_day" in f for f in prepared.feature_names)


def test_regression_iqr_winsorizing_caps_extreme_outliers() -> None:
    rng = np.random.default_rng(7)
    n = 100
    x = rng.normal(10.0, 2.0, size=n)
    x[0] = 5000.0  # extreme outlier
    y = 3.0 * rng.normal(0, 1, size=n) + 20.0

    df = pd.DataFrame({"x": x, "x2": rng.normal(size=n), "target": y})
    prepared = split_and_preprocess(df, target_column="target", problem_type="regression")

    assert np.all(np.isfinite(prepared.X_train))
    assert np.max(np.abs(prepared.X_train)) < 10.0
    assert any("IQR outlier winsorizing" in item for item in prepared.preprocessing_report)
