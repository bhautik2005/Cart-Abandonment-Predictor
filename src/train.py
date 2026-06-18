"""
train.py
--------
Trains and compares classification models for predicting `is_abandoned`
on the session-level feature matrix produced by `src/features.py`.

Models compared
----------------
  - Random Forest Classifier
  - XGBoost Classifier

For each model this module:
  1. Runs a lightweight randomized hyperparameter search.
  2. Evaluates Accuracy, Precision, Recall, F1-Score, and ROC-AUC on the
     held-out test set.
  3. Logs a confusion matrix.
  4. Logs feature importances (the behavioural drivers of abandonment).

The model with the highest F1-Score (configurable) is selected as the
"best" model and exported via joblib, along with a JSON metadata file
recording the comparison metrics and the chosen hyperparameters.
"""

import json
import os
from typing import Dict, List, Tuple

from src import compat  # noqa: F401 - import first: disables PyArrow string storage globally
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False

from src.logger import get_logger

logger = get_logger(__name__)

# Columns that must never be used as model inputs.
# Identifiers and the target itself are obvious exclusions. `num_purchases`
# and `num_removes` are ALSO excluded because they directly define/leak the
# target: is_abandoned = (num_carts > 0) & (num_purchases == 0). In a real
# deployment the model scores an IN-PROGRESS session for real-time
# intervention — at that point the purchase outcome is exactly what we are
# trying to predict, so it can never legitimately be used as an input.
NON_FEATURE_COLUMNS = {
    "user_session", "user_id", "is_abandoned",
    "num_purchases", "num_removes",
}

DEFAULT_SELECTION_METRIC = "f1_score"


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of columns usable as model features (numeric, non-ID)."""
    candidate_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    numeric_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])]
    dropped = set(candidate_cols) - set(numeric_cols)
    if dropped:
        logger.warning("Dropping non-numeric columns not usable as features: %s", dropped)
    return numeric_cols


def prepare_xy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "is_abandoned",
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """
    Validate inputs and split into X (features) / y (target) for both
    train and test sets, imputing any remaining missing numeric values.

    Returns
    -------
    (X_train, y_train, X_test, y_test, feature_columns)
    """
    for name, df in (("train_df", train_df), ("test_df", test_df)):
        if df is None or df.empty:
            logger.error("%s is empty or None — cannot prepare data for training.", name)
            raise ValueError(f"{name} must be a non-empty DataFrame.")
        if target_col not in df.columns:
            logger.error("%s is missing the target column '%s'.", name, target_col)
            raise ValueError(f"{name} must contain target column '{target_col}'.")

    feature_cols = get_feature_columns(train_df)
    if not feature_cols:
        logger.error("No usable numeric feature columns were found in train_df.")
        raise ValueError("No numeric feature columns available for training.")

    # Ensure both splits share identical feature columns (test may be missing
    # a one-hot category seen only in train, or vice versa) — align safely.
    missing_in_test = set(feature_cols) - set(test_df.columns)
    for col in missing_in_test:
        logger.warning("Feature '%s' missing in test_df; filling with 0.", col)
        test_df[col] = 0

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int).copy()

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=feature_cols, index=X_test.index)

    logger.info(
        "Prepared modelling data | features=%s | train_rows=%s | test_rows=%s | train_positive_rate=%.2f%%",
        len(feature_cols), len(X_train_imputed), len(X_test_imputed), y_train.mean() * 100,
    )

    return X_train_imputed, y_train, X_test_imputed, y_test, feature_cols


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict:
    """
    Compute and log the full evaluation suite for a fitted model:
    Accuracy, Precision, Recall, F1-Score, ROC-AUC, and a confusion matrix.

    Returns
    -------
    dict
        Metric name -> value, plus the raw confusion matrix as a list.
    """
    try:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }

        cm = confusion_matrix(y_test, y_pred)

        logger.info("===== Evaluation: %s =====", model_name)
        logger.info(
            "%s | Accuracy=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f | ROC-AUC=%.4f",
            model_name, metrics["accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1_score"], metrics["roc_auc"],
        )
        logger.info("%s | Confusion Matrix [[TN, FP], [FN, TP]] =\n%s", model_name, cm)
        logger.info("%s | Classification Report:\n%s", model_name,
                     classification_report(y_test, y_pred, zero_division=0))

        metrics["confusion_matrix"] = cm.tolist()
        return metrics

    except Exception as exc:
        logger.exception("Error evaluating model '%s': %s", model_name, exc)
        raise


def log_feature_importance(model, feature_cols: List[str], model_name: str, top_n: int = 15) -> pd.DataFrame:
    """
    Extract, log, and return feature importances for a fitted tree-based
    model — these are the behavioural drivers of cart abandonment.
    """
    try:
        if not hasattr(model, "feature_importances_"):
            logger.warning("Model '%s' has no feature_importances_ attribute.", model_name)
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        logger.info("===== Feature Importance: %s (top %s) =====", model_name, top_n)
        for _, row in importance_df.head(top_n).iterrows():
            logger.info("  %-25s importance=%.4f", row["feature"], row["importance"])

        return importance_df

    except Exception as exc:
        logger.exception("Error extracting feature importance for '%s': %s", model_name, exc)
        raise


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_iter: int = 10,
    cv: int = 3,
) -> RandomForestClassifier:
    """Train a Random Forest with a lightweight randomized hyperparameter search."""
    try:
        logger.info("Starting Random Forest hyperparameter search (n_iter=%s, cv=%s)...", n_iter, cv)

        logger.info(
            "Random Forest search will fit %s models (n_iter=%s x cv=%s folds). "
            "This can take a few minutes — progress will be logged as it runs.",
            n_iter * cv, n_iter, cv,
        )

        param_distributions = {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [None, 6, 10, 14, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
            "class_weight": ["balanced", None],
        }

        # NOTE: n_jobs=-1 only on the OUTER search, n_jobs=1 on the base
        # estimator. Setting n_jobs=-1 on BOTH causes nested parallelism —
        # each of the parallel CV folds tries to spawn its own pool of
        # worker processes, oversubscribing CPU cores. On Windows
        # (process-based 'loky' backend, no fork) this frequently looks
        # like the program has frozen rather than just being slow.
        base_model = RandomForestClassifier(random_state=random_state, n_jobs=1)

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
            verbose=2,
        )
        search.fit(X_train, y_train)

        logger.info("Random Forest best params: %s", search.best_params_)
        logger.info("Random Forest best CV F1-Score: %.4f", search.best_score_)

        return search.best_estimator_

    except Exception as exc:
        logger.exception("Error training Random Forest: %s", exc)
        raise


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_iter: int = 10,
    cv: int = 3,
):
    """Train an XGBoost classifier with a lightweight randomized hyperparameter search."""
    if not _XGBOOST_AVAILABLE:
        logger.error("xgboost is not installed; cannot train XGBoost model. Run `pip install xgboost`.")
        raise ImportError("xgboost is not installed. Install it via `pip install xgboost`.")

    try:
        logger.info("Starting XGBoost hyperparameter search (n_iter=%s, cv=%s)...", n_iter, cv)

        logger.info(
            "XGBoost search will fit %s models (n_iter=%s x cv=%s folds). "
            "This can take a few minutes — progress will be logged as it runs.",
            n_iter * cv, n_iter, cv,
        )

        # Handle class imbalance via scale_pos_weight (neg/pos ratio).
        n_pos = max(int(y_train.sum()), 1)
        n_neg = max(int(len(y_train) - n_pos), 1)
        scale_pos_weight = n_neg / n_pos

        param_distributions = {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [3, 4, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "min_child_weight": [1, 3, 5],
        }

        # n_jobs=1 on the base estimator, n_jobs=-1 on the search only —
        # same nested-parallelism reasoning as in train_random_forest above.
        # `use_label_encoder` is removed: it's deprecated/ignored on modern
        # xgboost and only generates noisy warnings.
        base_model = XGBClassifier(
            random_state=random_state,
            n_jobs=1,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
        )

        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
            verbose=2,
        )
        search.fit(X_train, y_train)

        logger.info("XGBoost best params: %s", search.best_params_)
        logger.info("XGBoost best CV F1-Score: %.4f", search.best_score_)

        return search.best_estimator_

    except Exception as exc:
        logger.exception("Error training XGBoost: %s", exc)
        raise


def select_best_model(
    results: Dict[str, Dict],
    metric: str = DEFAULT_SELECTION_METRIC,
) -> str:
    """
    Compare models on a chosen metric and return the name of the winner.

    Parameters
    ----------
    results : dict
        Mapping of model_name -> metrics dict (output of evaluate_model).
    metric : str
        Metric key to compare on (default: 'f1_score').

    Returns
    -------
    str
        Name of the best-performing model.
    """
    if not results:
        logger.error("select_best_model called with no results to compare.")
        raise ValueError("No model results available to compare.")

    try:
        comparison_df = pd.DataFrame({
            name: {k: v for k, v in m.items() if k != "confusion_matrix"}
            for name, m in results.items()
        }).T.sort_values(metric, ascending=False)

        logger.info("===== Model Comparison (sorted by %s) =====\n%s", metric, comparison_df)

        best_model_name = comparison_df.index[0]
        logger.info("Best model selected: '%s' (%s=%.4f)",
                     best_model_name, metric, comparison_df.loc[best_model_name, metric])
        return best_model_name

    except KeyError as exc:
        logger.exception("Selection metric '%s' not found in results: %s", metric, exc)
        raise


def save_model(model, feature_cols: List[str], model_dir: str, model_name: str = "best_model") -> str:
    """
    Persist the trained model and its feature column order via joblib so
    that inference code can reliably reconstruct the expected input shape.

    Returns
    -------
    str
        Path to the saved .pkl model file.
    """
    try:
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"{model_name}.pkl")
        joblib.dump({"model": model, "feature_columns": feature_cols}, model_path)
        logger.info("Saved trained model to: %s", model_path)
        return model_path
    except Exception as exc:
        logger.exception("Error saving model to '%s': %s", model_dir, exc)
        raise


def run_training_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_dir: str = "models",
    random_state: int = 42,
    n_iter: int = 10,
    cv: int = 3,
    selection_metric: str = DEFAULT_SELECTION_METRIC,
) -> Dict:
    """
    Full training entry point: prepare data -> train RF & XGBoost ->
    evaluate both -> log feature importances -> select & save the best.

    Returns
    -------
    dict
        Summary containing per-model metrics, the selected best model
        name, and the path the best model was saved to.
    """
    logger.info("===== TRAINING PIPELINE START =====")

    X_train, y_train, X_test, y_test, feature_cols = prepare_xy(train_df, test_df)

    trained_models = {}
    results = {}
    importances = {}

    # --- Random Forest ---
    rf_model = train_random_forest(X_train, y_train, random_state=random_state, n_iter=n_iter, cv=cv)
    trained_models["RandomForest"] = rf_model
    results["RandomForest"] = evaluate_model(rf_model, X_test, y_test, "RandomForest")
    importances["RandomForest"] = log_feature_importance(rf_model, feature_cols, "RandomForest")

    # --- XGBoost ---
    if _XGBOOST_AVAILABLE:
        xgb_model = train_xgboost(X_train, y_train, random_state=random_state, n_iter=n_iter, cv=cv)
        trained_models["XGBoost"] = xgb_model
        results["XGBoost"] = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
        importances["XGBoost"] = log_feature_importance(xgb_model, feature_cols, "XGBoost")
    else:
        logger.warning("Skipping XGBoost training because the package is not installed.")

    best_model_name = select_best_model(results, metric=selection_metric)
    best_model = trained_models[best_model_name]
    model_path = save_model(best_model, feature_cols, model_dir, model_name="best_model")

    metadata = {
        "best_model_name": best_model_name,
        "selection_metric": selection_metric,
        "feature_columns": feature_cols,
        "metrics": {name: {k: v for k, v in m.items() if k != "confusion_matrix"} for name, m in results.items()},
        "model_path": model_path,
    }
    metadata_path = os.path.join(model_dir, "training_metadata.json")
    try:
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved training metadata to: %s", metadata_path)
    except OSError as exc:
        logger.warning("Could not write training metadata to '%s': %s", metadata_path, exc)

    logger.info("===== TRAINING PIPELINE COMPLETE | Best model: %s =====", best_model_name)

    return {
        "results": results,
        "best_model_name": best_model_name,
        "model_path": model_path,
        "feature_importances": importances,
    }