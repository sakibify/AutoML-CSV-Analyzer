"""CSV validation, target column resolution, ID filtering, and problem type detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ProblemType = Literal["classification", "regression"]

KNOWN_TARGET_NAMES: tuple[str, ...] = (
    "target",
    "label",
    "class",
    "y",
    "output",
    "price",
    "salary",
    "survived",
    "outcome",
    "churn",
    "diagnosis",
    "species",
)

ID_NAME_PATTERN = re.compile(
    r"^(?:unnamed:\s*0|(?:row|record|user|passenger|customer|client|item|order|sample|transaction|emp|employee|student|patient)?_?(?:id|uuid|guid)|index)$",
    re.IGNORECASE,
)


class DatasetValidationError(ValueError):
    """Raised when an uploaded file violates CSV format, size, or shape constraints."""


@dataclass
class DetectionResult:
    """Output of dataset loading, target resolution, and problem type detection."""

    dataframe: pd.DataFrame
    problem_type: ProblemType
    target_column: str
    reasoning: str
    original_rows: int
    original_columns: int
    dropped_columns: list[str] = field(default_factory=list)
    report_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sanitize_filename(filename: str | None) -> str:
    """Sanitize a user-supplied filename and validate the .csv extension."""
    if not filename or not filename.strip():
        raise DatasetValidationError("Filename is missing. Please upload a valid .csv file.")

    base_name = Path(filename.strip()).name
    if not base_name.lower().endswith(".csv"):
        raise DatasetValidationError(
            f"Unsupported file format '{Path(base_name).suffix or base_name}'. Only .csv files are accepted."
        )

    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    cleaned = re.sub(r"_+", "_", cleaned).lstrip(".")
    if not cleaned or cleaned.lower() == ".csv":
        cleaned = "dataset.csv"
    if not cleaned.lower().endswith(".csv"):
        cleaned = f"{cleaned}.csv"
    return cleaned


def load_and_validate_csv(
    csv_path: Path,
    *,
    min_rows: int = 30,
    min_cols: int = 2,
    max_upload_bytes: int = 20 * 1024 * 1024,
) -> pd.DataFrame:
    """Load a CSV file safely from disk and verify size, text validity, and dimensions."""
    if not csv_path.exists():
        raise DatasetValidationError("Uploaded CSV file was not found.")

    file_size = csv_path.stat().st_size
    if file_size == 0:
        raise DatasetValidationError("Uploaded CSV file is empty (0 bytes).")
    if file_size > max_upload_bytes:
        max_mb = max_upload_bytes / (1024 * 1024)
        raise DatasetValidationError(
            f"File size ({file_size / (1024 * 1024):.1f} MB) exceeds the {max_mb:.0f} MB limit."
        )

    with csv_path.open("rb") as fh:
        head = fh.read(8192)
        if not head.strip():
            raise DatasetValidationError("Uploaded CSV file contains only whitespace.")
        if b"\x00" in head:
            raise DatasetValidationError(
                "Uploaded file appears to be binary rather than a valid UTF-8/text CSV."
            )

    df: pd.DataFrame | None = None
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(csv_path, encoding=encoding, low_memory=False)
            break
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetValidationError("Uploaded CSV file contains no parseable columns or rows.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetValidationError("Failed to parse CSV structure. Please verify delimiter and quoting.") from exc
        except Exception as exc:
            raise DatasetValidationError("Unable to read CSV file. Please verify it is well-formed.") from exc

    if df is None:
        raise DatasetValidationError("Unable to decode CSV text encoding.") from last_exc

    # Deduplicate and clean column headers without logging raw values
    cleaned_cols: list[str] = []
    seen_counts: dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        col_name = str(col).strip() or f"column_{idx + 1}"
        if col_name in seen_counts:
            seen_counts[col_name] += 1
            col_name = f"{col_name}_{seen_counts[col_name]}"
        else:
            seen_counts[col_name] = 0
        cleaned_cols.append(col_name)
    df.columns = cleaned_cols

    # Drop completely empty rows
    df = df.dropna(how="all").reset_index(drop=True)

    if df.shape[1] < min_cols:
        raise DatasetValidationError(
            f"Dataset must have at least {min_cols} columns, but found {df.shape[1]}."
        )
    if df.shape[0] < min_rows:
        raise DatasetValidationError(
            f"Dataset must have at least {min_rows} rows, but found {df.shape[0]}."
        )

    return df


def resolve_target_column(df: pd.DataFrame, requested_target: str | None = None) -> tuple[str, str]:
    """Return (target_column_name, resolution_source)."""
    columns = list(df.columns)
    if requested_target and requested_target.strip():
        candidate = requested_target.strip()
        if candidate in columns:
            return candidate, "selected by user"
        lower_map = {c.lower(): c for c in columns}
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()], "selected by user"
        raise DatasetValidationError(
            f"Requested target column '{candidate}' does not exist in dataset columns."
        )

    lower_to_actual = {c.strip().lower(): c for c in columns}
    for known in KNOWN_TARGET_NAMES:
        if known in lower_to_actual:
            return lower_to_actual[known], f"auto-detected by matching common target name '{known}'"

    return columns[-1], "auto-detected as the last column"


def _is_integer_like_numeric(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    if not np.all(np.isfinite(values)):
        return False
    return bool(np.all(np.isclose(values, np.round(values), atol=1e-8)))


def _detect_problem_type_for_series(
    series: pd.Series,
    target_col: str,
    target_source: str,
) -> tuple[ProblemType, str]:
    """Apply problem type rules on a non-null target series."""
    n_rows = len(series)

    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        str_series = series.astype(str).str.strip()
        unique_count = int(str_series.nunique(dropna=True))
        if unique_count < 2:
            raise DatasetValidationError(
                f"Target column '{target_col}' has only {unique_count} unique value; at least 2 classes are required."
            )
        if unique_count == n_rows and n_rows >= 20:
            raise DatasetValidationError(
                f"Target column '{target_col}' has a distinct text value in every row ({unique_count} unique values) "
                "and appears to be an identifier or free-text column rather than a prediction target."
            )
        reasoning = (
            f"Target '{target_col}' ({target_source}) is non-numeric ({series.dtype}) with "
            f"{unique_count} unique classes across {n_rows} rows, so classification was selected."
        )
        return "classification", reasoning

    numeric_vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if numeric_vals.size < 10:
        raise DatasetValidationError(
            f"Target column '{target_col}' has fewer than 10 valid numeric rows after cleaning."
        )

    int_like = _is_integer_like_numeric(numeric_vals)
    unique_vals = np.unique(np.round(numeric_vals) if int_like else numeric_vals)
    unique_count = int(unique_vals.size)
    if unique_count < 2:
        raise DatasetValidationError(
            f"Target column '{target_col}' is constant ({unique_count} unique value); at least 2 distinct values are required."
        )

    unique_ratio = unique_count / n_rows
    is_binary_codes = int_like and unique_count == 2 and set(unique_vals.astype(int).tolist()).issubset({-1, 0, 1})

    if int_like and unique_count <= 20 and (unique_ratio < 0.05 or is_binary_codes):
        reasoning = (
            f"Target '{target_col}' ({target_source}) has {unique_count} unique integer values "
            f"({unique_ratio:.1%} of {n_rows} rows), so classification was selected."
        )
        return "classification", reasoning

    if not int_like:
        detail = f"continuous floating-point values ({unique_count} unique values)"
    elif unique_count > 20:
        detail = f"{unique_count} unique integer values (> 20 threshold)"
    else:
        detail = f"{unique_count} unique integer values ({unique_ratio:.1%} of {n_rows} rows, >= 5% threshold)"

    reasoning = (
        f"Target '{target_col}' ({target_source}) is numeric with {detail}, so regression was selected."
    )
    return "regression", reasoning


def _is_id_like_column(series: pd.Series, col_name: str, total_rows: int) -> tuple[bool, str]:
    """Determine if a feature column is an ID/index column that should be dropped."""
    stripped_name = col_name.strip()
    if ID_NAME_PATTERN.match(stripped_name):
        return True, f"Dropped '{col_name}' because its column name matches an ID/index pattern."

    non_null = series.dropna()
    if len(non_null) != total_rows or total_rows < 2:
        return False, ""

    # Never treat continuous floating-point measurements as row IDs
    if pd.api.types.is_bool_dtype(series):
        return False, ""

    if not pd.api.types.is_numeric_dtype(series):
        str_vals = non_null.astype(str).str.strip()
        if int(str_vals.nunique()) == total_rows:
            return True, f"Dropped '{col_name}' because every row has a unique string/identifier value."
        return False, ""

    num_vals = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype=float)
    if _is_integer_like_numeric(num_vals) and int(np.unique(np.round(num_vals)).size) == total_rows:
        return True, f"Dropped '{col_name}' because every row has a unique integer value (ID-like)."

    return False, ""


def detect_dataset_and_problem(
    df: pd.DataFrame,
    requested_target: str | None = None,
    *,
    max_rows_sample: int = 50_000,
    min_rows_after_clean: int = 15,
) -> DetectionResult:
    """Clean target missing rows, detect problem type, drop ID columns, and cap large datasets."""
    work_df = df.copy()
    original_rows, original_columns = work_df.shape
    report_notes: list[str] = []
    warnings: list[str] = []
    dropped_columns: list[str] = []

    target_col, target_source = resolve_target_column(work_df, requested_target)

    # Normalize empty strings and infinities in target before dropping missing target rows
    target_series = work_df[target_col]
    if not pd.api.types.is_numeric_dtype(target_series) and not pd.api.types.is_bool_dtype(target_series):
        cleaned_target = target_series.replace(r"^\s*$", np.nan, regex=True)
        missing_mask = cleaned_target.isna()
    else:
        cleaned_target = target_series.replace([np.inf, -np.inf], np.nan)
        missing_mask = cleaned_target.isna()

    missing_target_count = int(missing_mask.sum())
    if missing_target_count > 0:
        work_df = work_df.loc[~missing_mask].reset_index(drop=True)
        report_notes.append(
            f"Dropped {missing_target_count} row(s) where target '{target_col}' was missing or non-finite."
        )

    if len(work_df) < min_rows_after_clean:
        raise DatasetValidationError(
            f"Only {len(work_df)} valid rows remain after removing missing values in target '{target_col}' "
            f"(minimum {min_rows_after_clean} required)."
        )

    problem_type, reasoning = _detect_problem_type_for_series(
        work_df[target_col], target_col, target_source
    )

    # Cap rows at max_rows_sample (50,000) using stratified or random sampling
    if len(work_df) > max_rows_sample:
        pre_sample_rows = len(work_df)
        if problem_type == "classification":
            try:
                frac = max_rows_sample / pre_sample_rows
                sampled_parts = [
                    grp.sample(
                        n=max(1, int(round(len(grp) * frac))),
                        random_state=42,
                    )
                    for _, grp in work_df.groupby(target_col, group_keys=False)
                ]
                sampled_df = pd.concat(sampled_parts, axis=0)
                if len(sampled_df) > max_rows_sample:
                    sampled_df = sampled_df.sample(n=max_rows_sample, random_state=42)
                work_df = sampled_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
                sample_kind = "stratified"
            except Exception:
                work_df = work_df.sample(n=max_rows_sample, random_state=42).reset_index(drop=True)
                sample_kind = "random"
        else:
            work_df = work_df.sample(n=max_rows_sample, random_state=42).reset_index(drop=True)
            sample_kind = "random"

        sample_msg = (
            f"Dataset had {pre_sample_rows:,} rows (> {max_rows_sample:,}); trained on a "
            f"{sample_kind} sample of {len(work_df):,} rows."
        )
        warnings.append(sample_msg)
        report_notes.append(sample_msg)

    # Drop ID-like feature columns
    feature_cols = [c for c in work_df.columns if c != target_col]
    for col in feature_cols:
        is_id, reason = _is_id_like_column(work_df[col], col, len(work_df))
        if is_id:
            dropped_columns.append(col)
            report_notes.append(reason)

    if dropped_columns:
        work_df = work_df.drop(columns=dropped_columns)

    remaining_features = [c for c in work_df.columns if c != target_col]
    if not remaining_features:
        raise DatasetValidationError(
            "No usable feature columns remain after removing ID-like columns."
        )

    return DetectionResult(
        dataframe=work_df,
        problem_type=problem_type,
        target_column=target_col,
        reasoning=reasoning,
        original_rows=original_rows,
        original_columns=original_columns,
        dropped_columns=dropped_columns,
        report_notes=report_notes,
        warnings=warnings,
    )
