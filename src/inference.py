"""
inference.py
------------
Inference helper functions for loading the model bundle and constructing
features from incoming real-time web payloads.
"""

import os
import joblib
import pandas as pd

DEFAULT_MODEL_PATH = os.path.join("models", "best_model.pkl")

class ModelLoadError(Exception):
    """Raised when the model fails to load."""
    pass

def load_model_bundle(path: str) -> dict:
    """Load the model bundle from path."""
    if not os.path.exists(path):
        raise ModelLoadError(f"Model file not found at {path}")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Failed to load model bundle: {exc}") from exc

def build_feature_vector(payload_dict: dict, feature_columns: list) -> pd.DataFrame:
    """Map real-time metrics payload to model expected feature columns."""
    duration = payload_dict.get("session_duration_sec", 0.0)
    total_views = payload_dict.get("total_page_views", 0.0)
    avg_price = payload_dict.get("avg_product_price", 0.0)
    unique_products = payload_dict.get("unique_products_viewed", 0.0)
    unique_brands = payload_dict.get("unique_brands_interacted", 0.0)
    views = payload_dict.get("view_count", 0.0)
    carts = payload_dict.get("cart_count", 0.0)
    
    events_per_minute = total_views / (duration / 60.0) if duration > 0 else total_views
    cart_to_view_ratio = carts / views if views > 0 else 0.0
    total_cart_value = carts * avg_price
    
    feats = {
        "num_events": total_views,
        "num_views": views,
        "num_carts": carts,
        "unique_products": unique_products,
        "unique_categories": min(unique_products, 2.0),
        "unique_brands": unique_brands,
        "unique_category_l1": 1.0,
        "avg_price": avg_price,
        "max_price": avg_price,
        "min_price": avg_price,
        "session_duration_sec": duration,
        "total_cart_value": total_cart_value,
        "events_per_minute": events_per_minute,
        "cart_to_view_ratio": cart_to_view_ratio,
    }
    
    # Fill in one-hot encoded category columns
    for col in feature_columns:
        if col not in feats:
            if col == "top_category_l1_unknown":
                feats[col] = 1.0
            else:
                feats[col] = 0.0
                
    df = pd.DataFrame([feats])
    return df[feature_columns]

def categorize_risk(prob: float) -> str:
    """Categorize probability into risk band."""
    if prob < 0.3:
        return "Low"
    elif prob < 0.7:
        return "Medium"
    else:
        return "High"

def recommend_trigger_action(prob: float, avg_price: float) -> str:
    """Suggest an intervention action for high-risk abandonment."""
    if prob >= 0.7:
        if avg_price > 200:
            return "Offer free shipping + $20 discount code"
        else:
            return "Offer 15% discount code"
    return None
