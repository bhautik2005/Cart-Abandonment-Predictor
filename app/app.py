"""
app.py
------
FastAPI backend serving the trained Cart Abandonment Predictor model.

Endpoints
---------
  GET  /health        -> liveness + model-loaded status (used by the
                          Streamlit dashboard's connection indicator)
  POST /api/predict    -> score a single active session, returns an
                          abandonment probability, risk category, and
                          (for high-risk sessions) a recommended
                          retention trigger_action.

Run with:
    uvicorn app:app --reload --port 8000

All incoming payloads and prediction results are logged to
logs/web_app.log via the native `logging` module (through src/logger.py's
shared RotatingFileHandler setup).
"""

import os
import time
from datetime import datetime, timezone
from typing import Optional

from src import compat  # noqa: F401 - import first: disables PyArrow string storage globally
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.logger import get_logger
from src.inference import (
    DEFAULT_MODEL_PATH,
    ModelLoadError,
    load_model_bundle,
    build_feature_vector,
    categorize_risk,
    recommend_trigger_action,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# App state — the model is loaded ONCE at startup, not per-request.
# ---------------------------------------------------------------------------
app_state = {"model_bundle": None, "model_load_error": None}

app = FastAPI(
    title="Cart Abandonment Predictor API",
    description="Real-time abandonment risk scoring for active e-commerce sessions.",
    version="1.0.0",
)

# CORS: harmless to enable even though the Streamlit dashboard calls this
# API server-side (not subject to browser CORS rules) — kept open in case
# a browser-based JS frontend is added later. Tighten `allow_origins` to
# specific domains before deploying this publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_model_on_startup() -> None:
    """Load the trained model once when the server starts."""
    try:
        app_state["model_bundle"] = load_model_bundle(DEFAULT_MODEL_PATH)
        app_state["model_load_error"] = None
        logger.info("Model loaded successfully at startup.")
    except ModelLoadError as exc:
        # Don't crash the whole server — surface a clear 503 per-request
        # instead, so the dashboard can show a friendly "model not ready"
        # state rather than the API failing to even start.
        app_state["model_bundle"] = None
        app_state["model_load_error"] = str(exc)
        logger.error("Model failed to load at startup: %s", exc)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class SessionPayload(BaseModel):
    """Simplified real-time metrics for a single active shopping session."""

    session_duration_sec: float = Field(..., ge=0, description="Seconds elapsed in the session so far.")
    total_page_views: float = Field(..., ge=0, description="Total page/interaction events in the session.")
    avg_product_price: float = Field(..., ge=0, description="Average price of products viewed/in cart.")
    unique_products_viewed: float = Field(..., ge=0, description="Count of distinct products viewed.")
    unique_brands_interacted: float = Field(..., ge=0, description="Count of distinct brands interacted with.")
    view_count: float = Field(..., ge=0, description="Number of product 'view' events.")
    cart_count: float = Field(..., ge=0, description="Number of 'add to cart' events.")


class PredictionResponse(BaseModel):
    abandonment_probability: float
    risk_category: str  # one of: "No Cart Activity", "Low", "Medium", "High"
    trigger_action: Optional[str] = None
    model_name: str
    timestamp: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> dict:
    """Lightweight liveness + model-readiness check for the dashboard."""
    model_ready = app_state["model_bundle"] is not None
    return {
        "status": "ok" if model_ready else "degraded",
        "model_loaded": model_ready,
        "model_load_error": app_state["model_load_error"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(payload: SessionPayload, request: Request) -> PredictionResponse:
    """
    Score a single active session and return its abandonment risk.

    Returns HTTP 503 if the model isn't loaded, HTTP 422 automatically
    (via pydantic) for malformed/out-of-range payloads, and HTTP 500 for
    any other unexpected failure — every branch is logged.
    """
    start_time = time.time()
    client_host = request.client.host if request.client else "unknown"
    logger.info("Incoming payload from %s: %s", client_host, payload.model_dump())

    if app_state["model_bundle"] is None:
        logger.error("Prediction request rejected — model not loaded (%s).", app_state["model_load_error"])
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available: {app_state['model_load_error']}",
        )

    # The model was trained ONLY on sessions with cart_count > 0 — that's
    # baked into the target's own definition (is_abandoned requires a cart
    # event). A session with zero cart activity is out-of-distribution for
    # this model: feeding it through anyway risks an extrapolated, unreliable
    # score. Since "cart abandonment" is undefined without a cart action in
    # the first place, this is also the semantically correct answer, not
    # just a safety fallback — so we bypass the model entirely here.
    if payload.cart_count == 0:
        logger.info(
            "Session has cart_count=0 — no cart activity to abandon. "
            "Returning a deterministic 'No Cart Activity' result without invoking the model."
        )
        return PredictionResponse(
            abandonment_probability=0.0,
            risk_category="No Cart Activity",
            trigger_action=None,
            model_name=type(app_state["model_bundle"]["model"]).__name__,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    try:
        bundle = app_state["model_bundle"]
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]

        X = build_feature_vector(payload.model_dump(), feature_columns)
        probability = float(model.predict_proba(X)[0, 1])
        risk_category = categorize_risk(probability)
        trigger_action = recommend_trigger_action(probability, payload.avg_product_price)

        response = PredictionResponse(
            abandonment_probability=round(probability, 4),
            risk_category=risk_category,
            trigger_action=trigger_action,
            model_name=type(model).__name__,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(
            "Prediction result | probability=%.4f | risk=%s | trigger=%s | latency_ms=%.1f",
            probability, risk_category, trigger_action, elapsed_ms,
        )
        return response

    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - last-resort safety net, fully logged.
        logger.exception("Unhandled error during prediction: %s", exc)
        raise HTTPException(status_code=500, detail=f"Internal error during prediction: {exc}") from exc


@app.get("/")
def root() -> dict:
    """Basic root route so hitting the base URL doesn't 404."""
    return {
        "service": "Cart Abandonment Predictor API",
        "docs": "/docs",
        "health": "/health",
        "predict_endpoint": "/api/predict (POST)",
    }