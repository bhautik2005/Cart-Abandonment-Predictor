"""
main.py
-------
End-to-end orchestrator for the Cart Abandonment Predictor pipeline.

Pipeline stages
---------------
  1. Data Pipeline   -> load raw clickstream CSV (chunked), run baseline
                        EDA, clean, split into train/test by session.
  2. Feature Engineering -> aggregate row-level events into session-level
                        features (separately for train/test to avoid
                        leakage), define `is_abandoned` target.
  3. Model Training   -> train & compare Random Forest and XGBoost,
                        evaluate, log feature importance, save the best
                        model.

Usage
-----
    python main.py --data data/raw/events.csv
    python main.py --data data/raw/events.csv --nrows 500000 --chunksize 100000
"""

import argparse
import os
import sys
import time

from src import compat  # noqa: F401 - import first: disables PyArrow string storage globally
import pandas as pd

from src.logger import get_logger
from src.data_pipeline import run_pipeline
from src.features import build_feature_matrix
from src.train import run_training_pipeline

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments for the pipeline."""
    parser = argparse.ArgumentParser(
        description="Cart Abandonment Predictor — end-to-end training pipeline."
    )
    parser.add_argument("--data", type=str, required=True,
                         help="Path to the raw clickstream CSV (Kaggle ecommerce-behavior dataset).")
    parser.add_argument("--chunksize", type=int, default=1_000_000,
                         help="Rows per chunk when reading the raw CSV (default: 1,000,000).")
    parser.add_argument("--nrows", type=int, default=None,
                         help="If set, only read this many rows total (useful for quick local testing).")
    parser.add_argument("--test-size", type=float, default=0.2,
                         help="Fraction of sessions held out for testing (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42,
                         help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                         help="Directory to save processed session-level feature CSVs.")
    parser.add_argument("--model-dir", type=str, default="models",
                         help="Directory to save the trained model and metadata.")
    parser.add_argument("--n-iter", type=int, default=10,
                         help="Number of hyperparameter search iterations per model (default: 10).")
    parser.add_argument("--cv", type=int, default=3,
                         help="Number of cross-validation folds during hyperparameter search (default: 3).")
    return parser.parse_args()


def main() -> int:
    """Run the full pipeline end-to-end. Returns a process exit code."""
    start_time = time.time()
    args = parse_args()

    logger.info("################ CART ABANDONMENT PREDICTOR — PIPELINE START ################")
    logger.info("Run configuration: %s", vars(args))

    try:
        # ---------------------------------------------------------------
        # Stage 1: Data Pipeline (load, EDA, clean, session-aware split)
        # ---------------------------------------------------------------
        train_raw, test_raw, eda_report = run_pipeline(
            path=args.data,
            chunksize=args.chunksize,
            nrows=args.nrows,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        logger.info("Baseline EDA summary: %s", eda_report)

        # ---------------------------------------------------------------
        # Stage 2: Feature Engineering (aggregate separately, no leakage)
        # ---------------------------------------------------------------
        train_features = build_feature_matrix(train_raw, apply_filter=True, encode_categories=True)
        test_features = build_feature_matrix(test_raw, apply_filter=True, encode_categories=True)

        if train_features.empty or test_features.empty:
            logger.error("Feature engineering produced an empty train or test set. Aborting.")
            return 1

        os.makedirs(args.output_dir, exist_ok=True)
        train_path = os.path.join(args.output_dir, "train_features.csv")
        test_path = os.path.join(args.output_dir, "test_features.csv")
        train_features.to_csv(train_path, index=False)
        test_features.to_csv(test_path, index=False)
        logger.info("Saved processed feature sets -> train: %s | test: %s", train_path, test_path)

        # ---------------------------------------------------------------
        # Stage 3: Model Training & Selection
        # ---------------------------------------------------------------
        training_summary = run_training_pipeline(
            train_df=train_features,
            test_df=test_features,
            model_dir=args.model_dir,
            random_state=args.random_state,
            n_iter=args.n_iter,
            cv=args.cv,
        )

        elapsed = time.time() - start_time
        logger.info(
            "Pipeline finished successfully in %.1f seconds | Best model: %s | Saved to: %s",
            elapsed, training_summary["best_model_name"], training_summary["model_path"],
        )
        logger.info("################ CART ABANDONMENT PREDICTOR — PIPELINE END ################")
        return 0

    except FileNotFoundError as exc:
        logger.error("Pipeline aborted — file not found: %s", exc)
        return 2
    except ValueError as exc:
        logger.error("Pipeline aborted — invalid input/data: %s", exc)
        return 3
    except ImportError as exc:
        logger.error("Pipeline aborted — missing dependency: %s", exc)
        return 4
    except Exception as exc:  # noqa: BLE001 - top-level safety net, fully logged.
        logger.exception("Pipeline aborted due to an unexpected error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())