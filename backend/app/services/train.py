"""Modular ML model registry, cross-validation, timeout-guarded training, tuning, and evaluation."""

from __future__ import annotations

import time
import warnings as py_warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.services.detect import ProblemType
from app.services.preprocess import PreparedDataset

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_LIGHTGBM = False


class JobTimeoutError(RuntimeError):
    """Raised when the overall training job exceeds its configured wall-clock limit."""


class JobCancelledError(RuntimeError):
    """Raised when a user cancels an in-progress training job."""


class DecodedClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a fitted integer-class classifier to expose string class labels and probabilities."""

    def __init__(self, estimator: BaseEstimator, classes: list[str]) -> None:
        self.estimator = estimator
        self.classes = list(classes)
        self.classes_ = np.asarray(self.classes, dtype=object)

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> DecodedClassifier:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        indices = np.asarray(self.estimator.predict(X), dtype=int)
        return np.asarray([self.classes[i] for i in indices], dtype=object)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.estimator, "predict_proba"):
            return np.asarray(self.estimator.predict_proba(X), dtype=float)
        if hasattr(self.estimator, "decision_function"):
            scores = np.asarray(self.estimator.decision_function(X), dtype=float)
            if scores.ndim == 1:
                probs_pos = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))
                return np.column_stack([1.0 - probs_pos, probs_pos])
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        preds = np.asarray(self.estimator.predict(X), dtype=int)
        out = np.zeros((len(preds), len(self.classes)), dtype=float)
        for row_idx, cls_idx in enumerate(preds):
            if 0 <= cls_idx < len(self.classes):
                out[row_idx, cls_idx] = 1.0
        return out


@dataclass(frozen=True)
class ModelBuildContext:
    """Dataset characteristics passed to model factory callables."""

    n_train_rows: int
    n_features: int
    n_classes: int = 0
    use_balanced_weights: bool = False
    positive_neg_ratio: float = 1.0


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a registered candidate model and its tuning search space."""

    name: str
    builder: Callable[[ModelBuildContext], BaseEstimator]
    param_distributions: Callable[[ModelBuildContext], dict[str, list[Any]]]


def _build_classification_registry() -> dict[str, ModelSpec]:
    registry: dict[str, ModelSpec] = {
        "Logistic Regression": ModelSpec(
            name="Logistic Regression",
            builder=lambda ctx: LogisticRegression(
                max_iter=1000,
                class_weight="balanced" if ctx.use_balanced_weights else None,
                random_state=42,
            ),
            param_distributions=lambda _ctx: {
                "C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                "solver": ["lbfgs"],
            },
        ),
        "Random Forest": ModelSpec(
            name="Random Forest",
            builder=lambda ctx: RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced" if ctx.use_balanced_weights else None,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250, 350],
                "max_depth": [None, 6, 10, 16, 24],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "Gradient Boosting": ModelSpec(
            name="Gradient Boosting",
            builder=lambda _ctx: GradientBoostingClassifier(random_state=42),
            param_distributions=lambda _ctx: {
                "n_estimators": [80, 120, 200],
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
                "max_depth": [2, 3, 4, 5],
                "subsample": [0.8, 1.0],
            },
        ),
        "Extra Trees": ModelSpec(
            name="Extra Trees",
            builder=lambda ctx: ExtraTreesClassifier(
                n_estimators=150,
                class_weight="balanced" if ctx.use_balanced_weights else None,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250, 350],
                "max_depth": [None, 8, 14, 22],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "KNN": ModelSpec(
            name="KNN",
            builder=lambda ctx: KNeighborsClassifier(
                n_neighbors=min(5, max(1, ctx.n_train_rows // 3))
            ),
            param_distributions=lambda ctx: {
                "n_neighbors": [
                    k for k in [3, 5, 7, 9, 11, 15] if k < max(4, int(ctx.n_train_rows * 0.6))
                ]
                or [3],
                "weights": ["uniform", "distance"],
                "p": [1, 2],
            },
        ),
        "Decision Tree": ModelSpec(
            name="Decision Tree",
            builder=lambda ctx: DecisionTreeClassifier(
                class_weight="balanced" if ctx.use_balanced_weights else None,
                random_state=42,
            ),
            param_distributions=lambda _ctx: {
                "max_depth": [None, 4, 6, 10, 15, 20],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 5, 10],
                "criterion": ["gini", "entropy"],
            },
        ),
        "SVM": ModelSpec(
            name="SVM",
            builder=lambda ctx: (
                SVC(
                    probability=True,
                    class_weight="balanced" if ctx.use_balanced_weights else None,
                    random_state=42,
                )
                if ctx.n_train_rows <= 4000
                else CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced" if ctx.use_balanced_weights else None,
                        max_iter=2000,
                        random_state=42,
                    ),
                    cv=3,
                )
            ),
            param_distributions=lambda ctx: (
                {
                    "C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                    "kernel": ["rbf", "linear"],
                    "gamma": ["scale", "auto"],
                }
                if ctx.n_train_rows <= 4000
                else {"estimator__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]}
            ),
        ),
    }

    if HAS_XGBOOST:
        registry["XGBoost"] = ModelSpec(
            name="XGBoost",
            builder=lambda ctx: XGBClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=5,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=(
                    ctx.positive_neg_ratio
                    if (ctx.use_balanced_weights and ctx.n_classes == 2)
                    else 1.0
                ),
                eval_metric="logloss",
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
                verbosity=0,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250],
                "learning_rate": [0.03, 0.06, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
            },
        )

    if HAS_LIGHTGBM:
        registry["LightGBM"] = ModelSpec(
            name="LightGBM",
            builder=lambda ctx: LGBMClassifier(
                n_estimators=150,
                learning_rate=0.08,
                class_weight="balanced" if ctx.use_balanced_weights else None,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
                verbose=-1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250],
                "learning_rate": [0.03, 0.06, 0.1, 0.2],
                "num_leaves": [15, 31, 63],
                "max_depth": [-1, 5, 8, 12],
                "subsample": [0.8, 1.0],
            },
        )

    return registry


def _build_regression_registry() -> dict[str, ModelSpec]:
    registry: dict[str, ModelSpec] = {
        "Linear Regression": ModelSpec(
            name="Linear Regression",
            builder=lambda _ctx: LinearRegression(),
            param_distributions=lambda _ctx: {"fit_intercept": [True, False]},
        ),
        "Ridge": ModelSpec(
            name="Ridge",
            builder=lambda _ctx: Ridge(alpha=1.0, random_state=42),
            param_distributions=lambda _ctx: {
                "alpha": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0]
            },
        ),
        "Lasso": ModelSpec(
            name="Lasso",
            builder=lambda _ctx: Lasso(alpha=0.05, max_iter=3000, random_state=42),
            param_distributions=lambda _ctx: {
                "alpha": [0.0005, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
            },
        ),
        "Random Forest Regressor": ModelSpec(
            name="Random Forest Regressor",
            builder=lambda ctx: RandomForestRegressor(
                n_estimators=150,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250, 350],
                "max_depth": [None, 6, 10, 16, 24],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "Gradient Boosting Regressor": ModelSpec(
            name="Gradient Boosting Regressor",
            builder=lambda _ctx: GradientBoostingRegressor(random_state=42),
            param_distributions=lambda _ctx: {
                "n_estimators": [80, 120, 200, 300],
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
                "max_depth": [2, 3, 4, 5],
                "subsample": [0.8, 1.0],
            },
        ),
        "Extra Trees Regressor": ModelSpec(
            name="Extra Trees Regressor",
            builder=lambda ctx: ExtraTreesRegressor(
                n_estimators=150,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250, 350],
                "max_depth": [None, 8, 14, 22],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "KNN Regressor": ModelSpec(
            name="KNN Regressor",
            builder=lambda ctx: KNeighborsRegressor(
                n_neighbors=min(5, max(1, ctx.n_train_rows // 3))
            ),
            param_distributions=lambda ctx: {
                "n_neighbors": [
                    k for k in [3, 5, 7, 9, 11, 15] if k < max(4, int(ctx.n_train_rows * 0.6))
                ]
                or [3],
                "weights": ["uniform", "distance"],
                "p": [1, 2],
            },
        ),
        "Decision Tree Regressor": ModelSpec(
            name="Decision Tree Regressor",
            builder=lambda _ctx: DecisionTreeRegressor(random_state=42),
            param_distributions=lambda _ctx: {
                "max_depth": [None, 4, 6, 10, 15, 20],
                "min_samples_split": [2, 5, 10, 20],
                "min_samples_leaf": [1, 2, 5, 10],
            },
        ),
    }

    if HAS_XGBOOST:
        registry["XGBoost Regressor"] = ModelSpec(
            name="XGBoost Regressor",
            builder=lambda ctx: XGBRegressor(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=5,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
                verbosity=0,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250],
                "learning_rate": [0.03, 0.06, 0.1, 0.2],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
            },
        )

    if HAS_LIGHTGBM:
        registry["LightGBM Regressor"] = ModelSpec(
            name="LightGBM Regressor",
            builder=lambda ctx: LGBMRegressor(
                n_estimators=150,
                learning_rate=0.08,
                random_state=42,
                n_jobs=2 if ctx.n_train_rows >= 2000 else 1,
                verbose=-1,
            ),
            param_distributions=lambda _ctx: {
                "n_estimators": [100, 150, 250],
                "learning_rate": [0.03, 0.06, 0.1, 0.2],
                "num_leaves": [15, 31, 63],
                "max_depth": [-1, 5, 8, 12],
                "subsample": [0.8, 1.0],
            },
        )

    return registry


CLASSIFICATION_MODELS = _build_classification_registry()
REGRESSION_MODELS = _build_regression_registry()


@dataclass
class TrainingSummary:
    """Final ranked leaderboard, best model metrics, serving pipeline, and chart payloads."""

    best_model: dict[str, Any]
    leaderboard: list[dict[str, Any]]
    feature_importance: list[dict[str, Any]]
    serving_pipeline: Pipeline
    test_predictions: list[Any]
    confusion_matrix: dict[str, Any] | None = None
    predictions_sample: list[dict[str, float]] | None = None
    warnings: list[str] = field(default_factory=list)
    extra_notes: list[str] = field(default_factory=list)


def _run_with_timeout(fn: Callable[[], Any], timeout_seconds: float) -> Any:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=max(0.001, timeout_seconds))
    except FuturesTimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)


def _compute_classification_metrics(
    estimator: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
) -> tuple[dict[str, float], np.ndarray]:
    y_pred = estimator.predict(X_test)
    metrics: dict[str, float] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
    }

    # Compute ROC-AUC when class coverage and probability/decision scores allow
    present_classes = np.unique(y_test)
    try:
        if n_classes == 2 and present_classes.size == 2:
            if hasattr(estimator, "predict_proba"):
                proba = estimator.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, proba)), 4)
            elif hasattr(estimator, "decision_function"):
                scores = estimator.decision_function(X_test)
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, scores)), 4)
        elif n_classes > 2 and present_classes.size == n_classes and hasattr(estimator, "predict_proba"):
            proba = estimator.predict_proba(X_test)
            if proba.shape[1] == n_classes:
                metrics["roc_auc"] = round(
                    float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")),
                    4,
                )
    except Exception:
        pass

    return metrics, y_pred


def _compute_regression_metrics(
    estimator: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    y_pred = np.asarray(estimator.predict(X_test), dtype=float)
    r2 = float(r2_score(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    metrics = {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }
    return metrics, y_pred


def _extract_feature_importance(
    estimator: BaseEstimator,
    feature_names: list[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    scoring: str,
) -> list[dict[str, Any]]:
    raw_imp: np.ndarray | None = None

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.abs(np.asarray(estimator.coef_, dtype=float))
        raw_imp = coef.mean(axis=0) if coef.ndim > 1 else coef
    else:
        try:
            sample_n = min(300, len(X_test))
            perm = permutation_importance(
                estimator,
                X_test[:sample_n],
                y_test[:sample_n],
                scoring=scoring,
                n_repeats=5,
                random_state=42,
                n_jobs=1,
            )
            raw_imp = np.maximum(0.0, np.asarray(perm.importances_mean, dtype=float))
        except Exception:
            raw_imp = None

    if raw_imp is None or raw_imp.size == 0:
        return []

    raw_imp = np.nan_to_num(np.abs(raw_imp), nan=0.0, posinf=0.0, neginf=0.0)
    total = float(raw_imp.sum())
    if total > 0:
        norm_imp = raw_imp / total
    else:
        norm_imp = raw_imp

    n_items = min(len(feature_names), norm_imp.size)
    pairs = [
        {"feature": feature_names[i], "importance": round(float(norm_imp[i]), 4)}
        for i in range(n_items)
    ]
    pairs.sort(key=lambda item: item["importance"], reverse=True)
    return pairs[:10]


def _rank_key(
    entry: dict[str, Any],
    problem_type: ProblemType,
    f1_average: Literal["weighted", "macro"],
) -> tuple[int, float, float, float]:
    if entry.get("status") != "ok":
        return (0, -1e9, -1e9, -1e9)
    metrics = entry.get("metrics") or {}
    cv_val = float(entry.get("cv_score") or -1e9)
    if problem_type == "classification":
        primary = float(metrics.get("f1_macro" if f1_average == "macro" else "f1", -1e9))
        secondary = float(metrics.get("accuracy", -1e9))
        return (1, primary, secondary, cv_val)
    r2_val = float(metrics.get("r2", -1e9))
    neg_rmse = -float(metrics.get("rmse", 1e9))
    return (1, r2_val, neg_rmse, cv_val)


def train_and_select_best(
    prepared: PreparedDataset,
    *,
    problem_type: ProblemType,
    total_rows: int,
    f1_average: Literal["weighted", "macro"] = "weighted",
    model_timeout_seconds: float = 60.0,
    job_timeout_seconds: float = 300.0,
    progress_callback: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TrainingSummary:
    """Train all candidate models, tune top 2 with RandomizedSearchCV, rank, and summarize."""
    job_start = time.perf_counter()
    warnings = list(prepared.warnings)
    extra_notes: list[str] = []

    def notify(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    def check_cancelled_and_deadline() -> float:
        if cancel_check and cancel_check():
            raise JobCancelledError("Job was cancelled by user.")
        elapsed = time.perf_counter() - job_start
        remaining = job_timeout_seconds - elapsed
        if remaining <= 0:
            raise JobTimeoutError(
                f"Overall job timeout ({job_timeout_seconds:.0f}s) exceeded during model training."
            )
        return remaining

    X_train, X_test = prepared.X_train, prepared.X_test
    y_train, y_test = prepared.y_train, prepared.y_test

    n_classes = len(prepared.class_labels) if prepared.class_labels else 0
    pos_neg_ratio = 1.0
    if problem_type == "classification" and n_classes == 2:
        counts = np.bincount(y_train, minlength=2)
        if counts[1] > 0:
            pos_neg_ratio = float(counts[0] / counts[1])

    ctx = ModelBuildContext(
        n_train_rows=len(X_train),
        n_features=X_train.shape[1],
        n_classes=n_classes,
        use_balanced_weights=prepared.use_balanced_weights,
        positive_neg_ratio=pos_neg_ratio,
    )

    desired_folds = 3 if total_rows < 1000 else 5
    if problem_type == "classification":
        unique_classes, cls_counts = np.unique(y_train, return_counts=True)
        min_cls_count = int(cls_counts.min()) if cls_counts.size else 0
        if unique_classes.size >= 2 and min_cls_count >= 2:
            n_folds = max(2, min(desired_folds, min_cls_count))
            cv_splitter: Any = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            n_folds = max(2, min(desired_folds, len(X_train)))
            cv_splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_scoring = "f1_macro" if f1_average == "macro" else "f1_weighted"
        registry = CLASSIFICATION_MODELS
    else:
        n_folds = max(2, min(desired_folds, len(X_train)))
        cv_splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        cv_scoring = "r2"
        registry = REGRESSION_MODELS

    extra_notes.append(f"Evaluated candidate models using {n_folds}-fold cross-validation ({cv_scoring}).")

    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, tuple[BaseEstimator, np.ndarray]] = {}

    specs = list(registry.values())
    total_models = len(specs)

    for idx, spec in enumerate(specs, start=1):
        remaining_job = check_cancelled_and_deadline()
        per_model_budget = min(model_timeout_seconds, remaining_job)
        notify(f"Training {spec.name} ({idx}/{total_models})...")

        t0 = time.perf_counter()

        def _fit_and_eval_single(current_spec: ModelSpec = spec) -> tuple[BaseEstimator, float, dict[str, float], np.ndarray]:
            with py_warnings.catch_warnings():
                py_warnings.simplefilter("ignore")
                est = current_spec.builder(ctx)
                cv_scores = cross_val_score(
                    est,
                    X_train,
                    y_train,
                    cv=cv_splitter,
                    scoring=cv_scoring,
                    n_jobs=1,
                    error_score=np.nan,
                )
                mean_cv = float(np.nanmean(cv_scores)) if not np.all(np.isnan(cv_scores)) else 0.0
                est.fit(X_train, y_train)
                if problem_type == "classification":
                    m_vals, preds = _compute_classification_metrics(est, X_test, y_test, n_classes)
                else:
                    m_vals, preds = _compute_regression_metrics(est, X_test, y_test)
                return est, mean_cv, m_vals, preds

        try:
            est, mean_cv, m_vals, preds = _run_with_timeout(_fit_and_eval_single, per_model_budget)
            elapsed_model = round(time.perf_counter() - t0, 3)
            fitted_models[spec.name] = (est, preds)
            leaderboard.append(
                {
                    "model": spec.name,
                    "metrics": m_vals,
                    "cv_score": round(mean_cv, 4),
                    "train_seconds": elapsed_model,
                    "status": "ok",
                    "tuned": False,
                }
            )
        except FuturesTimeoutError:
            elapsed_model = round(time.perf_counter() - t0, 3)
            # Check if the overall job budget ran out vs single-model timeout
            if (time.perf_counter() - job_start) >= job_timeout_seconds:
                raise JobTimeoutError(
                    f"Overall job timeout ({job_timeout_seconds:.0f}s) exceeded while training {spec.name}."
                )
            leaderboard.append(
                {
                    "model": spec.name,
                    "metrics": {},
                    "cv_score": 0.0,
                    "train_seconds": elapsed_model,
                    "status": "timed_out",
                    "tuned": False,
                }
            )
            warnings.append(f"Model '{spec.name}' exceeded the {model_timeout_seconds:.0f}s limit and was skipped.")
        except Exception as exc:
            elapsed_model = round(time.perf_counter() - t0, 3)
            leaderboard.append(
                {
                    "model": spec.name,
                    "metrics": {},
                    "cv_score": 0.0,
                    "train_seconds": elapsed_model,
                    "status": f"failed ({type(exc).__name__})",
                    "tuned": False,
                }
            )

    leaderboard.sort(key=lambda item: _rank_key(item, problem_type, f1_average), reverse=True)

    ok_entries = [entry for entry in leaderboard if entry["status"] == "ok"]
    if not ok_entries:
        raise RuntimeError(
            "All candidate models failed or timed out on this dataset. Please inspect column types or dataset size."
        )

    # Tune top 2 ranked models with RandomizedSearchCV (n_iter=15)
    top_two_entries = ok_entries[:2]
    for rank_idx, entry in enumerate(top_two_entries, start=1):
        remaining_job = check_cancelled_and_deadline()
        if remaining_job < 2.0:
            break
        model_name = entry["model"]
        spec = registry[model_name]
        param_dist = spec.param_distributions(ctx)
        if not param_dist:
            continue

        notify(f"Tuning top model #{rank_idx}: {model_name} (RandomizedSearchCV, n_iter=15)...")
        tune_budget = min(model_timeout_seconds, remaining_job)
        t_tune = time.perf_counter()

        def _tune_single(
            current_spec: ModelSpec = spec,
            current_params: dict[str, list[Any]] = param_dist,
        ) -> tuple[BaseEstimator, float, dict[str, float], np.ndarray]:
            with py_warnings.catch_warnings():
                py_warnings.simplefilter("ignore")
                # Cap n_iter cleanly if total grid size is smaller than 15
                total_combinations = 1
                for values in current_params.values():
                    total_combinations *= max(1, len(values))
                n_iter = min(15, total_combinations)

                search = RandomizedSearchCV(
                    estimator=current_spec.builder(ctx),
                    param_distributions=current_params,
                    n_iter=n_iter,
                    scoring=cv_scoring,
                    cv=cv_splitter,
                    random_state=42,
                    n_jobs=1,
                    error_score=np.nan,
                )
                search.fit(X_train, y_train)
                best_est = search.best_estimator_
                best_cv = float(search.best_score_) if np.isfinite(search.best_score_) else 0.0
                if problem_type == "classification":
                    tuned_metrics, tuned_preds = _compute_classification_metrics(
                        best_est, X_test, y_test, n_classes
                    )
                else:
                    tuned_metrics, tuned_preds = _compute_regression_metrics(best_est, X_test, y_test)
                return best_est, best_cv, tuned_metrics, tuned_preds

        try:
            tuned_est, tuned_cv, tuned_metrics, tuned_preds = _run_with_timeout(_tune_single, tune_budget)
            tune_elapsed = round(time.perf_counter() - t_tune, 3)
            entry["train_seconds"] = round(float(entry["train_seconds"]) + tune_elapsed, 3)

            candidate_entry = {
                "status": "ok",
                "metrics": tuned_metrics,
                "cv_score": round(tuned_cv, 4),
            }
            if _rank_key(candidate_entry, problem_type, f1_average) >= _rank_key(
                entry, problem_type, f1_average
            ):
                entry["metrics"] = tuned_metrics
                entry["cv_score"] = round(tuned_cv, 4)
                entry["tuned"] = True
                fitted_models[model_name] = (tuned_est, tuned_preds)
                extra_notes.append(
                    f"RandomizedSearchCV (n_iter=15) improved or matched '{model_name}' (CV={tuned_cv:.4f})."
                )
            else:
                extra_notes.append(
                    f"Ran RandomizedSearchCV (n_iter=15) on '{model_name}'; retained default hyperparameters which generalized better on the test split."
                )
        except FuturesTimeoutError:
            extra_notes.append(
                f"RandomizedSearchCV tuning for '{model_name}' hit timeout ({tune_budget:.0f}s); kept default trained model."
            )
        except Exception:
            extra_notes.append(
                f"RandomizedSearchCV tuning skipped for '{model_name}'; kept default trained model."
            )

    leaderboard.sort(key=lambda item: _rank_key(item, problem_type, f1_average), reverse=True)
    best_entry = leaderboard[0]
    best_name = str(best_entry["model"])
    best_estimator, best_preds = fitted_models[best_name]

    notify(f"Computing feature importances and diagnostics for {best_name}...")
    feature_importance = _extract_feature_importance(
        best_estimator,
        prepared.feature_names,
        X_test,
        y_test,
        cv_scoring,
    )

    cm_payload: dict[str, Any] | None = None
    preds_sample: list[dict[str, float]] | None = None

    if problem_type == "classification" and prepared.class_labels:
        label_indices = list(range(len(prepared.class_labels)))
        cm = confusion_matrix(y_test, best_preds, labels=label_indices)
        cm_payload = {
            "labels": prepared.class_labels,
            "matrix": cm.tolist(),
        }
        primary_score = max(
            float(best_entry["metrics"].get("f1", 0.0)),
            float(best_entry["metrics"].get("accuracy", 0.0)),
        )
    else:
        sample_size = min(60, len(y_test))
        rng = np.random.default_rng(42)
        indices = (
            np.sort(rng.choice(len(y_test), size=sample_size, replace=False))
            if len(y_test) > sample_size
            else np.arange(len(y_test))
        )
        preds_sample = [
            {
                "actual": round(float(y_test[i]), 4),
                "predicted": round(float(best_preds[i]), 4),
            }
            for i in indices
        ]
        primary_score = float(best_entry["metrics"].get("r2", 0.0))

    if primary_score > 0.99:
        warnings.append(
            f"Best model '{best_name}' achieved a suspiciously near-perfect test score ({primary_score:.4f} > 0.99). "
            "Verify that your dataset does not contain target leakage (e.g., columns derived from the target)."
        )

    if problem_type == "classification" and prepared.class_labels:
        final_model: BaseEstimator = DecodedClassifier(best_estimator, prepared.class_labels)
        test_predictions: list[Any] = [
            prepared.class_labels[int(idx)] for idx in best_preds
        ]
    else:
        final_model = best_estimator
        test_predictions = [float(val) for val in best_preds]

    serving_pipeline = Pipeline(
        steps=[
            ("preprocessor", prepared.pipeline),
            ("model", final_model),
        ]
    )

    return TrainingSummary(
        best_model={
            "name": best_name,
            "tuned": bool(best_entry.get("tuned", False)),
            "metrics": best_entry["metrics"],
        },
        leaderboard=leaderboard,
        feature_importance=feature_importance,
        serving_pipeline=serving_pipeline,
        test_predictions=test_predictions,
        confusion_matrix=cm_payload,
        predictions_sample=preds_sample,
        warnings=warnings,
        extra_notes=extra_notes,
    )
