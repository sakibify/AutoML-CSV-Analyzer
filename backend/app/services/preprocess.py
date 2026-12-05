"""Leak-free train/test splitting and scikit-learn preprocessing pipeline."""

from __future__ import annotations

import warnings as py_warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

from app.services.detect import DatasetValidationError, ProblemType


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clip numeric features to [Q1 - factor*IQR, Q3 + factor*IQR] learned from training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | None = None) -> IQRWinsorizer:
        arr = np.asarray(X, dtype=float)
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("ignore", category=RuntimeWarning)
            q1 = np.nanpercentile(arr, 25, axis=0)
            q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        # Only clip columns that have positive spread
        valid_spread = np.isfinite(iqr) & (iqr > 0)
        self.lower_bounds_ = np.where(valid_spread, q1 - self.factor * iqr, -np.inf)
        self.upper_bounds_ = np.where(valid_spread, q3 + self.factor * iqr, np.inf)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=float).copy()
        for col_idx in range(arr.shape[1]):
            col = arr[:, col_idx]
            mask = np.isfinite(col)
            if np.any(mask):
                arr[mask, col_idx] = np.clip(
                    col[mask],
                    self.lower_bounds_[col_idx],
                    self.upper_bounds_[col_idx],
                )
        return arr

    def get_feature_names_out(self, input_features: list[str] | np.ndarray | None = None) -> np.ndarray:
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def _looks_like_numeric_strings(series: pd.Series) -> bool:
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    cleaned = non_null.astype(str).str.strip()
    cleaned = cleaned[~cleaned.isin(["", "?", "NA", "N/A", "null", "None", "nan", "NaN"])]
    if len(cleaned) == 0:
        return False
    converted = pd.to_numeric(cleaned, errors="coerce")
    return float(converted.notna().mean()) >= 0.85


def _looks_like_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False

    non_null = series.dropna()
    if len(non_null) < 5:
        return False
    sample = non_null.head(200).astype(str).str.strip()
    sample = sample[sample != ""]
    if len(sample) < 5:
        return False
    # Require plausible date length and separator characters so short codes aren't misread as dates
    if float(sample.str.len().mean()) < 6.0:
        return False
    has_date_sep = sample.str.contains(r"[-/:T\s]", regex=True)
    if float(has_date_sep.mean()) < 0.8:
        return False

    with py_warnings.catch_warnings():
        py_warnings.simplefilter("ignore", category=UserWarning)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except TypeError:
            parsed = pd.to_datetime(sample, errors="coerce")
    return float(parsed.notna().mean()) >= 0.80


class FiniteArrayTransformer(BaseEstimator, TransformerMixin):
    """Ensure the transformed numeric matrix is float64 and finite."""

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | None = None) -> FiniteArrayTransformer:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype="float64")
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


class DataHygieneTransformer(BaseEstimator, TransformerMixin):
    """Apply column selection, infinity cleanup, numeric coercion, boolean normalization, and datetime expansion."""

    def __init__(
        self,
        *,
        kept_columns: list[str],
        numeric_coerce_cols: list[str],
        bool_cols: list[str],
        datetime_cols: list[str],
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> None:
        self.kept_columns = kept_columns
        self.numeric_coerce_cols = numeric_coerce_cols
        self.bool_cols = bool_cols
        self.datetime_cols = datetime_cols
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> DataHygieneTransformer:
        self.is_fitted_ = True
        return self

    @staticmethod
    def _normalize_bool_value(val: Any) -> Any:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        if isinstance(val, (bool, np.bool_)):
            return "true" if bool(val) else "false"
        text = str(val).strip().lower()
        if text in ("", "nan", "none", "<na>", "null"):
            return np.nan
        if text in ("true", "1", "1.0", "yes"):
            return "true"
        if text in ("false", "0", "0.0", "no"):
            return "false"
        return text

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)

        for col in self.kept_columns:
            if col not in X.columns:
                out[col] = np.nan
            else:
                out[col] = X[col]

        for col in self.numeric_coerce_cols:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        for col in self.datetime_cols:
            raw_col = out[col] if col in out.columns else pd.Series(np.nan, index=X.index)
            with py_warnings.catch_warnings():
                py_warnings.simplefilter("ignore", category=UserWarning)
                try:
                    dt = pd.to_datetime(raw_col, errors="coerce", format="mixed")
                except TypeError:
                    dt = pd.to_datetime(raw_col, errors="coerce")
            out[f"{col}_year"] = dt.dt.year.astype("float64")
            out[f"{col}_month"] = dt.dt.month.astype("float64")
            out[f"{col}_day"] = dt.dt.day.astype("float64")
            out[f"{col}_weekday"] = dt.dt.day_of_week.astype("float64")
            if col in out.columns:
                out = out.drop(columns=[col])

        for col in self.numeric_cols:
            if col in out.columns:
                vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype="float64", copy=True)
                vals[~np.isfinite(vals)] = np.nan
                out[col] = vals
            else:
                out[col] = np.nan

        bool_set = set(self.bool_cols)
        for col in self.categorical_cols:
            if col in out.columns:
                s = out[col]
                if col in bool_set:
                    normed = [self._normalize_bool_value(v) for v in s.tolist()]
                    out[col] = pd.Series(normed, index=X.index, dtype=object)
                else:
                    mask = s.isna()
                    cleaned = s.astype(str).str.strip()
                    mask = mask | (cleaned == "") | (cleaned.isin(["nan", "NaN", "None", "<NA>"]))
                    obj_arr = cleaned.to_numpy(dtype=object, copy=True)
                    obj_arr[mask.to_numpy(dtype=bool, copy=True)] = np.nan
                    out[col] = pd.Series(obj_arr, index=X.index, dtype=object)
            else:
                out[col] = pd.Series(np.nan, index=X.index, dtype=object)

        ordered_cols = [c for c in (self.numeric_cols + self.categorical_cols) if c in out.columns]
        return out[ordered_cols]


@dataclass
class PreparedDataset:
    """Split and preprocessed arrays plus metadata needed for training, schema, and reporting."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    feature_names: list[str]
    pipeline: Pipeline
    schema: dict[str, Any]
    label_encoder: LabelEncoder | None
    class_labels: list[str] | None
    use_balanced_weights: bool
    dropped_columns: list[str] = field(default_factory=list)
    preprocessing_report: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _clean_transformed_feature_names(raw_names: list[str] | np.ndarray) -> list[str]:
    cleaned: list[str] = []
    for name in raw_names:
        text = str(name)
        for prefix in ("num__", "cat_low__", "cat_high__", "remainder__"):
            if text.startswith(prefix):
                text = text[len(prefix) :]
                break
        cleaned.append(text)
    return cleaned


def split_and_preprocess(
    df: pd.DataFrame,
    *,
    target_column: str,
    problem_type: ProblemType,
    initial_dropped_columns: list[str] | None = None,
    initial_report_notes: list[str] | None = None,
    initial_warnings: list[str] | None = None,
) -> PreparedDataset:
    """Split dataset 80/20 before fitting any transformer, then fit sklearn preprocessing on train only."""
    report = list(initial_report_notes or [])
    warnings = list(initial_warnings or [])
    dropped_columns = list(initial_dropped_columns or [])

    X_raw = df.drop(columns=[target_column]).copy()
    y_raw = df[target_column].copy()

    label_encoder: LabelEncoder | None = None
    class_labels: list[str] | None = None
    use_balanced_weights = False

    if problem_type == "classification":
        if pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw):
            num_y = pd.to_numeric(y_raw, errors="coerce")
            if np.all(np.isclose(num_y.to_numpy(dtype=float), np.round(num_y.to_numpy(dtype=float)))):
                y_str = np.round(num_y).astype(int).astype(str)
            else:
                y_str = y_raw.astype(str).str.strip()
        else:
            y_str = y_raw.astype(str).str.strip()

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_str)
        class_labels = [str(lbl) for lbl in label_encoder.classes_]
        report.append(
            f"Encoded target '{target_column}' with LabelEncoder ({len(class_labels)} classes: "
            f"{', '.join(class_labels[:8])}{'...' if len(class_labels) > 8 else ''})."
        )

        _, counts = np.unique(y_encoded, return_counts=True)
        min_class_samples = int(counts.min())
        if min_class_samples >= 2:
            X_train_df, X_test_df, y_train, y_test = train_test_split(
                X_raw,
                y_encoded,
                test_size=0.2,
                random_state=42,
                stratify=y_encoded,
            )
            report.append("Performed stratified 80/20 train/test split (random_state=42).")
        else:
            X_train_df, X_test_df, y_train, y_test = train_test_split(
                X_raw,
                y_encoded,
                test_size=0.2,
                random_state=42,
            )
            rare_msg = (
                "At least one class had fewer than 2 samples; fell back to non-stratified 80/20 train/test split."
            )
            report.append(rare_msg)
            warnings.append(rare_msg)

        _, train_counts = np.unique(y_train, return_counts=True)
        minority_ratio = float(train_counts.min() / len(y_train))
        if minority_ratio < 0.10:
            use_balanced_weights = True
            imbalance_msg = (
                f"Detected strong class imbalance (minority class represents {minority_ratio:.1%} of training rows < 10%); "
                "enabled class_weight='balanced' on supported models."
            )
            report.append(imbalance_msg)
            warnings.append(imbalance_msg)
    else:
        y_numeric = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype="float64")
        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_raw,
            y_numeric,
            test_size=0.2,
            random_state=42,
        )
        report.append("Performed 80/20 train/test split (random_state=42) prior to fitting preprocessors.")

    # Inspect ONLY X_train_df to prevent any data leakage from X_test_df
    train_work = X_train_df.copy()

    # Replace infinities on train copy to accurately compute missing ratios
    for col in train_work.columns:
        if pd.api.types.is_numeric_dtype(train_work[col]) and not pd.api.types.is_bool_dtype(train_work[col]):
            arr = pd.to_numeric(train_work[col], errors="coerce").to_numpy(dtype=float, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            train_work[col] = arr
        elif not pd.api.types.is_bool_dtype(train_work[col]):
            s = train_work[col]
            empty_mask = s.isna() | (s.astype(str).str.strip() == "")
            cleaned_vals = s.astype(object).to_numpy(dtype=object, copy=True)
            cleaned_vals[empty_mask.to_numpy(dtype=bool, copy=True)] = np.nan
            train_work[col] = pd.Series(cleaned_vals, index=train_work.index, dtype=object)

    kept_columns: list[str] = []
    for col in train_work.columns:
        missing_ratio = float(train_work[col].isna().mean())
        if missing_ratio > 0.60:
            dropped_columns.append(col)
            report.append(f"Dropped '{col}' because {missing_ratio:.1%} of training values were missing (> 60%).")
            continue

        unique_non_null = int(train_work[col].nunique(dropna=True))
        if unique_non_null <= 1:
            dropped_columns.append(col)
            report.append(f"Dropped '{col}' because it is constant on the training set ({unique_non_null} unique value).")
            continue

        kept_columns.append(col)

    if not kept_columns:
        raise DatasetValidationError(
            "All feature columns were dropped (either >60% missing, constant, or ID-like). No features remain for training."
        )

    numeric_coerce_cols: list[str] = []
    bool_cols: list[str] = []
    datetime_cols: list[str] = []
    raw_numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in kept_columns:
        s = train_work[col]
        if pd.api.types.is_bool_dtype(s):
            bool_cols.append(col)
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            raw_numeric_cols.append(col)
        elif _looks_like_numeric_strings(s):
            numeric_coerce_cols.append(col)
            raw_numeric_cols.append(col)
        elif _looks_like_datetime(s):
            datetime_cols.append(col)
        else:
            categorical_cols.append(col)

    usable_datetime_cols: list[str] = []
    expanded_datetime_cols: list[str] = []
    for col in datetime_cols:
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("ignore", category=UserWarning)
            try:
                dt = pd.to_datetime(train_work[col], errors="coerce", format="mixed")
            except TypeError:
                dt = pd.to_datetime(train_work[col], errors="coerce")
        extracted_candidates = {
            f"{col}_year": dt.dt.year,
            f"{col}_month": dt.dt.month,
            f"{col}_day": dt.dt.day,
            f"{col}_weekday": dt.dt.day_of_week,
        }
        kept_parts: list[str] = []
        for dt_col_name, dt_series in extracted_candidates.items():
            if int(dt_series.nunique(dropna=True)) > 1:
                expanded_datetime_cols.append(dt_col_name)
                kept_parts.append(dt_col_name.split("_")[-1])
        if kept_parts:
            usable_datetime_cols.append(col)
            report.append(
                f"Parsed datetime column '{col}', extracted ({', '.join(kept_parts)}), and dropped original column inside pipeline."
            )
        else:
            dropped_columns.append(col)
            kept_columns = [c for c in kept_columns if c != col]
            report.append(f"Dropped datetime column '{col}' because extracted date components were constant.")

    numeric_cols = raw_numeric_cols + expanded_datetime_cols

    low_card_cols: list[str] = []
    high_card_cols: list[str] = []
    for col in categorical_cols:
        n_unique = int(train_work[col].dropna().astype(str).str.strip().nunique())
        if n_unique <= 15:
            low_card_cols.append(col)
        else:
            high_card_cols.append(col)

    if not numeric_cols and not low_card_cols and not high_card_cols:
        raise DatasetValidationError("No usable numeric or categorical features remain after preprocessing.")

    hygiene = DataHygieneTransformer(
        kept_columns=kept_columns,
        numeric_coerce_cols=numeric_coerce_cols,
        bool_cols=bool_cols,
        datetime_cols=usable_datetime_cols,
        numeric_cols=numeric_cols,
        categorical_cols=low_card_cols + high_card_cols,
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, BaseEstimator]] = []
        if problem_type == "regression":
            num_steps.append(("winsorizer", IQRWinsorizer(factor=1.5)))
        num_steps.extend(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", Pipeline(steps=num_steps), numeric_cols))
        if problem_type == "regression":
            report.append(
                f"Numeric features ({len(numeric_cols)}): applied IQR outlier winsorizing, median imputation, and StandardScaler (fit on train only)."
            )
        else:
            report.append(
                f"Numeric features ({len(numeric_cols)}): applied median imputation and StandardScaler (fit on train only)."
            )

    if low_card_cols:
        low_cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat_low", low_cat_pipe, low_card_cols))
        report.append(
            f"Low-cardinality categorical features ({len(low_card_cols)}: {', '.join(low_card_cols[:5])}{'...' if len(low_card_cols) > 5 else ''}): "
            "applied most-frequent imputation and OneHotEncoder(handle_unknown='ignore')."
        )

    if high_card_cols:
        high_cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ordinal",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("cat_high", high_cat_pipe, high_card_cols))
        report.append(
            f"High-cardinality categorical features ({len(high_card_cols)}: {', '.join(high_card_cols[:5])}{'...' if len(high_card_cols) > 5 else ''}): "
            "applied most-frequent imputation and OrdinalEncoder with unknown-category handling."
        )

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )

    full_pipeline = Pipeline(
        steps=[
            ("hygiene", hygiene),
            ("columns", col_transformer),
            ("finite", FiniteArrayTransformer()),
        ]
    )

    X_train_processed = np.asarray(full_pipeline.fit_transform(X_train_df), dtype="float64")
    X_test_processed = np.asarray(full_pipeline.transform(X_test_df), dtype="float64")

    try:
        raw_names = col_transformer.get_feature_names_out()
        feature_names = _clean_transformed_feature_names(raw_names)
    except Exception:
        feature_names = [f"feature_{i + 1}" for i in range(X_train_processed.shape[1])]

    schema = _build_input_schema(
        X_train_df=X_train_df,
        train_work=train_work,
        kept_columns=kept_columns,
        raw_numeric_cols=raw_numeric_cols,
        bool_cols=bool_cols,
        datetime_cols=usable_datetime_cols,
        problem_type=problem_type,
        target_column=target_column,
        class_labels=class_labels,
    )

    return PreparedDataset(
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        X_train_raw=X_train_df[kept_columns].copy(),
        X_test_raw=X_test_df[kept_columns].copy(),
        feature_names=feature_names,
        pipeline=full_pipeline,
        schema=schema,
        label_encoder=label_encoder,
        class_labels=class_labels,
        use_balanced_weights=use_balanced_weights,
        dropped_columns=dropped_columns,
        preprocessing_report=report,
        warnings=warnings,
    )


def _build_input_schema(
    *,
    X_train_df: pd.DataFrame,
    train_work: pd.DataFrame,
    kept_columns: list[str],
    raw_numeric_cols: list[str],
    bool_cols: list[str],
    datetime_cols: list[str],
    problem_type: ProblemType,
    target_column: str,
    class_labels: list[str] | None,
) -> dict[str, Any]:
    """Build raw input schema from training split in training column order."""
    raw_num_set = set(raw_numeric_cols)
    bool_set = set(bool_cols)
    dt_set = set(datetime_cols)

    features_schema: list[dict[str, Any]] = []
    for col in kept_columns:
        nullable = bool(train_work[col].isna().any())

        if col in raw_num_set:
            vals = pd.to_numeric(train_work[col], errors="coerce").dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                features_schema.append(
                    {
                        "name": col,
                        "type": "numeric",
                        "min": 0,
                        "max": 1,
                        "median": 0,
                        "step": 0.01,
                        "nullable": True,
                    }
                )
                continue

            raw_min = float(np.min(vals))
            raw_max = float(np.max(vals))
            median_val = float(np.median(vals))
            p1, p25, p75, p99 = np.percentile(vals, [1, 25, 75, 99])
            iqr = float(p75 - p25)
            has_extreme_outliers = iqr > 0 and (
                raw_max > float(p75) + 3.0 * iqr or raw_min < float(p25) - 3.0 * iqr
            )
            if has_extreme_outliers and p99 > p1:
                disp_min, disp_max = float(p1), float(p99)
            else:
                disp_min, disp_max = raw_min, raw_max

            is_int = bool(np.all(np.isclose(vals, np.round(vals), atol=1e-8)))
            if is_int:
                features_schema.append(
                    {
                        "name": col,
                        "type": "numeric",
                        "min": int(round(disp_min)),
                        "max": int(round(disp_max)),
                        "median": int(round(median_val)),
                        "step": 1,
                        "nullable": nullable,
                    }
                )
            else:
                span = abs(disp_max - disp_min)
                step = 0.1 if span >= 100 else (0.01 if span >= 1 else 0.001)
                features_schema.append(
                    {
                        "name": col,
                        "type": "numeric",
                        "min": round(disp_min, 4),
                        "max": round(disp_max, 4),
                        "median": round(median_val, 4),
                        "step": step,
                        "nullable": nullable,
                    }
                )
        elif col in bool_set:
            normed = [
                DataHygieneTransformer._normalize_bool_value(v)
                for v in X_train_df[col].tolist()
            ]
            vc = pd.Series([v for v in normed if isinstance(v, str)]).value_counts()
            ordered = [str(k) for k in vc.index]
            for default_bool in ("true", "false"):
                if default_bool not in ordered:
                    ordered.append(default_bool)
            features_schema.append(
                {
                    "name": col,
                    "type": "categorical",
                    "categories": ordered[:50],
                    "nullable": nullable,
                }
            )
        elif col in dt_set:
            features_schema.append(
                {
                    "name": col,
                    "type": "text",
                    "nullable": nullable,
                }
            )
        else:
            s_clean = train_work[col].dropna().astype(str).str.strip()
            s_clean = s_clean[(s_clean != "") & (~s_clean.isin(["nan", "NaN", "None", "<NA>"]))]
            vc = s_clean.value_counts()
            if len(vc) > 50:
                features_schema.append(
                    {
                        "name": col,
                        "type": "text",
                        "nullable": nullable,
                    }
                )
            else:
                features_schema.append(
                    {
                        "name": col,
                        "type": "categorical",
                        "categories": [str(k) for k in vc.index[:50]],
                        "nullable": nullable,
                    }
                )

    schema: dict[str, Any] = {
        "problem_type": problem_type,
        "target_column": target_column,
    }
    if problem_type == "classification" and class_labels is not None:
        schema["classes"] = list(class_labels)
    schema["features"] = features_schema
    return schema
