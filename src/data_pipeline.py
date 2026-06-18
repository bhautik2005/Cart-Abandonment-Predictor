"""
data_pipeline.py
-----------------
Handles ingestion and baseline preparation of the raw clickstream dataset
(ecommerce-behavior-data-from-multi-category-store).

Responsibilities
-----------------
1. Memory-efficient loading of multi-GB CSV files via chunked reads with
   dtype downcasting applied to every chunk before concatenation.
2. Baseline EDA: missing values, duplicate rows, basic cardinality checks.
3. Cleaning: dropping exact duplicate events, normalising missing
   categorical values.
4. Session-aware train/test splitting: splits are made on unique
   `user_session` IDs (not on raw rows) so that all events belonging to a
   given session stay together on one side of the split. This prevents
   data leakage once events are aggregated into session-level features.

This module operates on the RAW row-level event stream. Aggregation into
one-row-per-session feature vectors happens in `src/features.py`.
"""

import os
from typing import Tuple, Dict, Optional

from src import compat  # noqa: F401 - import first: disables PyArrow string storage globally
import numpy as np
import pandas as pd

from src.logger import get_logger, log_dataframe_shape

logger = get_logger(__name__)

# Columns expected in the raw Kaggle dataset.
REQUIRED_COLUMNS = [
    "event_time", "event_type", "product_id", "category_id",
    "category_code", "brand", "price", "user_id", "user_session",
]

VALID_EVENT_TYPES = {"view", "cart", "purchase", "remove_from_cart"}


def validate_input_path(path: str) -> None:
    """
    Confirm the raw CSV exists and is non-empty before we attempt to read it.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the file exists but is empty (0 bytes).
    """
    if not os.path.isfile(path):
        logger.error("Input data file not found at path: %s", path)
        raise FileNotFoundError(f"Input data file not found: {path}")

    if os.path.getsize(path) == 0:
        logger.error("Input data file is empty: %s", path)
        raise ValueError(f"Input data file is empty: {path}")

    logger.info("Validated input file exists: %s (%.2f MB)",
                path, os.path.getsize(path) / (1024 ** 2))


def _optimize_dtypes(chunk: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast numeric columns and convert low/medium-cardinality string
    columns to `category` dtype to drastically cut memory usage on a
    multi-GB clickstream file.

    Parameters
    ----------
    chunk : pd.DataFrame
        A single chunk of raw rows as read from the CSV.

    Returns
    -------
    pd.DataFrame
        The same chunk with optimized dtypes.
    """
    try:
        if "price" in chunk.columns:
            chunk["price"] = pd.to_numeric(chunk["price"], errors="coerce").astype("float32")

        if "product_id" in chunk.columns:
            chunk["product_id"] = pd.to_numeric(chunk["product_id"], errors="coerce").astype("Int64")

        if "category_id" in chunk.columns:
            chunk["category_id"] = pd.to_numeric(chunk["category_id"], errors="coerce").astype("Int64")

        if "user_id" in chunk.columns:
            chunk["user_id"] = pd.to_numeric(chunk["user_id"], errors="coerce").astype("Int64")

        # Low-cardinality columns benefit hugely from `category` dtype.
        for col in ("event_type", "category_code", "brand"):
            if col in chunk.columns:
                chunk[col] = chunk[col].astype("category")

        if "event_time" in chunk.columns:
            chunk["event_time"] = pd.to_datetime(chunk["event_time"], errors="coerce", utc=True)

        # user_session is high-cardinality (a UUID per session); keep as
        # string/object rather than category to avoid huge category maps
        # blowing up memory during chunk-wise concatenation.
        if "user_session" in chunk.columns:
            # Force plain numpy object dtype with native python str values.
            # On pandas builds where string inference defaults to a
            # PyArrow-backed StringDtype, plain `.astype(str)` can still
            # leave the column Arrow-backed, which causes downstream
            # `.unique()` to return an Arrow extension array — and shuffling
            # that array (in split_sessions) can be catastrophically slow.
            # The extra `.astype(object)` guarantees a regular numpy array.
            chunk["user_session"] = chunk["user_session"].astype(str).astype(object)

    except Exception as exc:
        logger.exception("Failed while optimizing dtypes on a chunk: %s", exc)
        raise

    return chunk


def load_raw_data(
    path: str,
    chunksize: int = 1_000_000,
    nrows: Optional[int] = None,
    usecols: Optional[list] = None,
) -> pd.DataFrame:
    """
    Load a (potentially multi-GB) clickstream CSV in chunks, optimizing
    memory on every chunk before concatenation.

    Parameters
    ----------
    path : str
        Path to the raw CSV file.
    chunksize : int
        Number of rows to read per chunk. Tune this down on
        memory-constrained machines.
    nrows : int, optional
        If provided, stop after reading approximately this many rows.
        Useful for fast local testing on a sample of a multi-GB file.
    usecols : list, optional
        Restrict the columns read from disk to reduce memory further.

    Returns
    -------
    pd.DataFrame
        The fully loaded, dtype-optimized DataFrame.

    Raises
    ------
    FileNotFoundError, ValueError
        Propagated from `validate_input_path`.
    RuntimeError
        If no rows could be read at all (e.g. malformed file).
    """
    validate_input_path(path)
    logger.info("Starting chunked load: path=%s chunksize=%s nrows=%s", path, chunksize, nrows)

    chunks = []
    rows_read = 0

    try:
        reader = pd.read_csv(
            path,
            chunksize=chunksize,
            usecols=usecols,
            on_bad_lines="warn",
        )

        for i, chunk in enumerate(reader):
            missing_cols = set(REQUIRED_COLUMNS) - set(chunk.columns)
            if missing_cols and usecols is None:
                logger.error("Chunk %s missing expected columns: %s", i, missing_cols)
                raise ValueError(f"Raw data missing required columns: {missing_cols}")

            chunk = _optimize_dtypes(chunk)
            chunks.append(chunk)
            rows_read += len(chunk)

            logger.debug("Loaded chunk %s | rows_in_chunk=%s | total_rows_so_far=%s",
                         i, len(chunk), rows_read)

            if nrows is not None and rows_read >= nrows:
                logger.info("Reached requested nrows=%s, stopping early.", nrows)
                break

    except pd.errors.ParserError as exc:
        logger.exception("CSV parsing error while reading %s", path)
        raise RuntimeError(f"Failed to parse CSV at {path}: {exc}") from exc
    except Exception as exc:
        logger.exception("Unexpected error while loading raw data from %s", path)
        raise

    if not chunks:
        logger.error("No data chunks were read from %s", path)
        raise RuntimeError(f"No rows could be read from {path}")

    df = pd.concat(chunks, ignore_index=True)

    if nrows is not None and len(df) > nrows:
        df = df.iloc[:nrows].copy()

    log_dataframe_shape(logger, df, "raw_data_loaded")
    return df


def run_baseline_eda(df: pd.DataFrame) -> Dict:
    """
    Compute baseline EDA diagnostics: missing values, duplicate rows, and
    basic cardinality stats. Results are logged and also returned so the
    caller can persist them (e.g. into an EDA report).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned or raw row-level event DataFrame.

    Returns
    -------
    dict
        Dictionary summarizing missing values, duplicate counts, and
        cardinality per key column.
    """
    if df.empty:
        logger.warning("run_baseline_eda called on an empty DataFrame.")
        return {"missing_values": {}, "duplicate_rows": 0, "cardinality": {}}

    try:
        missing_counts = df.isna().sum()
        missing_pct = (missing_counts / len(df) * 100).round(2)
        missing_summary = {
            col: {"missing_count": int(missing_counts[col]), "missing_pct": float(missing_pct[col])}
            for col in df.columns if missing_counts[col] > 0
        }

        duplicate_rows = int(df.duplicated().sum())

        cardinality = {}
        for col in ("event_type", "brand", "category_code", "user_session", "user_id", "product_id"):
            if col in df.columns:
                cardinality[col] = int(df[col].nunique(dropna=True))

        logger.info("Baseline EDA -> missing columns: %s | duplicate_rows: %s | cardinality: %s",
                     len(missing_summary), duplicate_rows, cardinality)

        for col, stats in missing_summary.items():
            logger.info("  Missing | %-15s | count=%s (%s%%)", col, stats["missing_count"], stats["missing_pct"])

        return {
            "missing_values": missing_summary,
            "duplicate_rows": duplicate_rows,
            "cardinality": cardinality,
        }

    except Exception as exc:
        logger.exception("Error while running baseline EDA: %s", exc)
        raise


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply baseline cleaning to the raw event stream:
      - Drop exact duplicate rows.
      - Drop rows with null user_session / event_type / event_time (unusable).
      - Fill missing brand / category_code with an explicit 'unknown' label.
      - Validate event_type values against the known vocabulary.

    Parameters
    ----------
    df : pd.DataFrame
        Raw, dtype-optimized event DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for feature engineering.
    """
    if df.empty:
        logger.warning("clean_data called on an empty DataFrame; returning as-is.")
        return df

    try:
        before = len(df)
        df = df.drop_duplicates()
        log_dataframe_shape(logger, df, "after_drop_duplicates")
        logger.info("Removed %s exact duplicate rows.", before - len(df))

        before = len(df)
        df = df.dropna(subset=["user_session", "event_type", "event_time"])
        logger.info("Removed %s rows with null session/event_type/event_time.", before - len(df))

        if "brand" in df.columns:
            if df["brand"].dtype.name == "category" and "unknown" not in df["brand"].cat.categories:
                df["brand"] = df["brand"].cat.add_categories(["unknown"])
            df["brand"] = df["brand"].fillna("unknown")

        if "category_code" in df.columns:
            if df["category_code"].dtype.name == "category" and "unknown" not in df["category_code"].cat.categories:
                df["category_code"] = df["category_code"].cat.add_categories(["unknown"])
            df["category_code"] = df["category_code"].fillna("unknown")

        invalid_event_mask = ~df["event_type"].astype(str).isin(VALID_EVENT_TYPES)
        n_invalid = int(invalid_event_mask.sum())
        if n_invalid > 0:
            logger.warning("Dropping %s rows with unrecognized event_type values.", n_invalid)
            df = df.loc[~invalid_event_mask].copy()

        log_dataframe_shape(logger, df, "after_clean_data")
        return df

    except Exception as exc:
        logger.exception("Error while cleaning data: %s", exc)
        raise


def split_sessions(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the raw event-level data into train/test sets at the SESSION
    level, not the row level. This guarantees no single user_session has
    some of its events in train and others in test, which would otherwise
    leak information once we aggregate to session-level features.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned row-level event DataFrame containing 'user_session'.
    test_size : float
        Fraction of unique sessions to allocate to the test set.
    random_state : int
        Seed for reproducible splits.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        train_df, test_df — both still in row-level (event) form.
    """
    if "user_session" not in df.columns:
        logger.error("split_sessions requires a 'user_session' column.")
        raise ValueError("DataFrame must contain 'user_session' to split by session.")

    if not (0.0 < test_size < 1.0):
        logger.error("Invalid test_size=%s; must be between 0 and 1.", test_size)
        raise ValueError("test_size must be strictly between 0 and 1.")

    try:
        rng = np.random.default_rng(random_state)

        # IMPORTANT: force a plain numpy object array here. Some pandas
        # builds (notably recent Anaconda distributions with PyArrow-backed
        # strings enabled) return an ArrowStringArray / ArrowExtensionArray
        # from .unique(). numpy's rng.shuffle() does in-place element swaps,
        # which on an Arrow-backed (immutable-buffer) array can degrade to
        # near O(n^2) instead of O(n) — for 100k+ sessions this looks
        # exactly like a frozen/hung process but is really just an
        # extremely slow shuffle. Converting to a native numpy object array
        # first, then permuting *indices* (cheap, vectorized) rather than
        # shuffling the array of strings directly, avoids this entirely.
        unique_sessions = np.asarray(df["user_session"].unique(), dtype=object)
        n_sessions = len(unique_sessions)

        if n_sessions < 2:
            logger.error("Not enough unique sessions (%s) to perform a split.", n_sessions)
            raise ValueError("Need at least 2 unique sessions to split into train/test.")

        logger.info("Shuffling %s unique sessions for train/test split...", n_sessions)
        permuted_idx = rng.permutation(n_sessions)
        shuffled = unique_sessions[permuted_idx]
        logger.info("Session shuffle complete.")

        n_test = max(1, int(round(n_sessions * test_size)))
        test_sessions = set(shuffled[:n_test])
        train_sessions = set(shuffled[n_test:])

        train_df = df[df["user_session"].isin(train_sessions)].copy()
        test_df = df[df["user_session"].isin(test_sessions)].copy()

        logger.info(
            "Session split complete | total_sessions=%s | train_sessions=%s | test_sessions=%s",
            n_sessions, len(train_sessions), len(test_sessions),
        )
        log_dataframe_shape(logger, train_df, "train_rows")
        log_dataframe_shape(logger, test_df, "test_rows")

        return train_df, test_df

    except Exception as exc:
        logger.exception("Error while splitting sessions into train/test: %s", exc)
        raise


def run_pipeline(
    path: str,
    chunksize: int = 1_000_000,
    nrows: Optional[int] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Convenience entry point that runs load -> EDA -> clean -> split in
    sequence, as called from main.py.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame, dict)
        train_df, test_df (row-level, cleaned), and the baseline EDA report
        (computed on the cleaned full dataset, before splitting).
    """
    logger.info("===== DATA PIPELINE START =====")
    raw_df = load_raw_data(path, chunksize=chunksize, nrows=nrows)
    eda_report = run_baseline_eda(raw_df)
    clean_df = clean_data(raw_df)
    train_df, test_df = split_sessions(clean_df, test_size=test_size, random_state=random_state)
    logger.info("===== DATA PIPELINE COMPLETE =====")
    return train_df, test_df, eda_report