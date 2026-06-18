"""
features.py
------------
Transforms cleaned, row-level clickstream events into a row-per-session
feature matrix suitable for binary classification.

Target definition
------------------
`is_abandoned` = 1 if a session added at least one item to the cart
                   (cart event count > 0) AND never completed a purchase
                   (purchase event count == 0)
                = 0 if the session completed at least one purchase.

Sessions that never touched the cart at all (pure browsing) are not a
meaningful instance of "cart abandonment" and are filtered out by
`filter_abandonment_candidates` before modelling — this keeps the target
well-defined and avoids diluting the model with irrelevant browse-only
traffic.
"""

from typing import Optional

from src import compat  # noqa: F401 - import first: disables PyArrow string storage globally
import numpy as np
import pandas as pd

from src.logger import get_logger, log_dataframe_shape

logger = get_logger(__name__)


def build_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate row-level events into one row per `user_session`.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned, row-level event data containing at minimum:
        event_time, event_type, product_id, category_id, category_code,
        brand, price, user_id, user_session.

    Returns
    -------
    pd.DataFrame
        Session-level feature matrix, one row per user_session.
    """
    required = {"event_time", "event_type", "product_id", "category_id",
                "category_code", "brand", "price", "user_id", "user_session"}
    missing = required - set(df.columns)
    if missing:
        logger.error("build_session_features missing required columns: %s", missing)
        raise ValueError(f"Missing required columns for feature engineering: {missing}")

    if df.empty:
        logger.warning("build_session_features called on an empty DataFrame.")
        return pd.DataFrame()

    try:
        logger.info("Building session-level features from %s raw events...", len(df))

        df = df.copy()
        df["is_view"] = (df["event_type"] == "view").astype("int8")
        df["is_cart"] = (df["event_type"] == "cart").astype("int8")
        df["is_purchase"] = (df["event_type"] == "purchase").astype("int8")
        df["is_remove"] = (df["event_type"] == "remove_from_cart").astype("int8")

        # Top-level product category, e.g. "electronics" from
        # "electronics.smartphone" — useful as a coarse categorical signal.
        df["category_l1"] = (
            df["category_code"].astype(str).str.split(".").str[0].replace({"nan": "unknown"})
        )

        grouped = df.groupby("user_session", sort=False)

        session_features = grouped.agg(
            user_id=("user_id", "first"),
            session_start=("event_time", "min"),
            session_end=("event_time", "max"),
            num_events=("event_type", "count"),
            num_views=("is_view", "sum"),
            num_carts=("is_cart", "sum"),
            num_purchases=("is_purchase", "sum"),
            num_removes=("is_remove", "sum"),
            unique_products=("product_id", "nunique"),
            unique_categories=("category_id", "nunique"),
            unique_brands=("brand", "nunique"),
            unique_category_l1=("category_l1", "nunique"),
            avg_price=("price", "mean"),
            max_price=("price", "max"),
            min_price=("price", "min"),
            top_category_l1=("category_l1", lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"),
        ).reset_index()

        # Session duration in seconds (0 for single-event sessions).
        session_features["session_duration_sec"] = (
            (session_features["session_end"] - session_features["session_start"])
            .dt.total_seconds()
            .clip(lower=0)
            .fillna(0)
        )

        # Total monetary value of items added to cart during the session.
        cart_value = (
            df.loc[df["is_cart"] == 1]
            .groupby("user_session", sort=False)["price"]
            .sum()
            .rename("total_cart_value")
        )
        session_features = session_features.merge(cart_value, on="user_session", how="left")
        session_features["total_cart_value"] = session_features["total_cart_value"].fillna(0.0)

        # Engagement ratios — cheap but informative behavioural signals.
        session_features["events_per_minute"] = np.where(
            session_features["session_duration_sec"] > 0,
            session_features["num_events"] / (session_features["session_duration_sec"] / 60.0),
            session_features["num_events"].astype(float),
        )
        session_features["cart_to_view_ratio"] = np.where(
            session_features["num_views"] > 0,
            session_features["num_carts"] / session_features["num_views"],
            0.0,
        )

        # Target definition.
        session_features["is_abandoned"] = np.where(
            (session_features["num_carts"] > 0) & (session_features["num_purchases"] == 0),
            1, 0,
        ).astype("int8")

        session_features = session_features.drop(columns=["session_start", "session_end"])

        log_dataframe_shape(logger, session_features, "session_features_built")
        logger.info(
            "Session feature build complete | sessions=%s | abandonment_rate=%.2f%%",
            len(session_features),
            session_features["is_abandoned"].mean() * 100 if len(session_features) else 0.0,
        )

        return session_features

    except Exception as exc:
        logger.exception("Error while building session features: %s", exc)
        raise


def filter_abandonment_candidates(session_df: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict the session feature matrix to sessions where the target is
    meaningful, i.e. at least one item was added to the cart. Pure
    browse-only sessions (no cart event at all) are excluded since
    "abandonment" does not apply to them.

    Parameters
    ----------
    session_df : pd.DataFrame
        Output of `build_session_features`.

    Returns
    -------
    pd.DataFrame
        Filtered session feature matrix containing only cart-touching
        sessions.
    """
    if session_df.empty:
        logger.warning("filter_abandonment_candidates called on an empty DataFrame.")
        return session_df

    try:
        before = len(session_df)
        filtered = session_df.loc[session_df["num_carts"] > 0].copy()
        logger.info(
            "Filtered to cart-touching sessions | before=%s | after=%s | dropped=%s",
            before, len(filtered), before - len(filtered),
        )
        if len(filtered) == 0:
            logger.warning("No sessions with cart activity found after filtering.")
        return filtered

    except Exception as exc:
        logger.exception("Error while filtering abandonment candidates: %s", exc)
        raise


def encode_categorical_features(
    session_df: pd.DataFrame,
    category_col: str = "top_category_l1",
    min_frequency: int = 20,
) -> pd.DataFrame:
    """
    One-hot encode the coarse top-level category feature, collapsing rare
    categories into a single 'other' bucket to keep dimensionality under
    control.

    Parameters
    ----------
    session_df : pd.DataFrame
        Session feature matrix containing `category_col`.
    category_col : str
        Name of the categorical column to encode.
    min_frequency : int
        Categories occurring fewer than this many times are grouped
        into 'other' before one-hot encoding.

    Returns
    -------
    pd.DataFrame
        Session feature matrix with `category_col` replaced by one-hot
        encoded dummy columns (prefixed with the original column name).
    """
    if category_col not in session_df.columns:
        logger.warning("encode_categorical_features: column '%s' not found, skipping.", category_col)
        return session_df

    try:
        df = session_df.copy()
        freq = df[category_col].value_counts()
        rare = freq[freq < min_frequency].index
        if len(rare) > 0:
            logger.info("Collapsing %s rare categories in '%s' into 'other'.", len(rare), category_col)
            df[category_col] = df[category_col].where(~df[category_col].isin(rare), "other")

        dummies = pd.get_dummies(df[category_col], prefix=category_col)
        df = pd.concat([df.drop(columns=[category_col]), dummies], axis=1)

        logger.info("One-hot encoded '%s' into %s dummy columns.", category_col, dummies.shape[1])
        return df

    except Exception as exc:
        logger.exception("Error while encoding categorical feature '%s': %s", category_col, exc)
        raise


def build_feature_matrix(
    df: pd.DataFrame,
    apply_filter: bool = True,
    encode_categories: bool = True,
) -> pd.DataFrame:
    """
    Full feature engineering entry point: aggregate -> filter -> encode.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned row-level event data (train OR test split — call this
        separately on each to avoid leakage).
    apply_filter : bool
        Whether to drop browse-only sessions (recommended: True).
    encode_categories : bool
        Whether to one-hot encode the coarse category feature.

    Returns
    -------
    pd.DataFrame
        Final session-level feature matrix ready for modelling.
    """
    session_df = build_session_features(df)
    if apply_filter:
        session_df = filter_abandonment_candidates(session_df)
    if encode_categories:
        session_df = encode_categorical_features(session_df)
    return session_df