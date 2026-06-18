"""
dashboard.py
------------
Streamlit frontend for the Cart Abandonment Predictor — a dark-mode
Customer Retention Dashboard that talks to the FastAPI backend (app.py)
over HTTP.

Run with:
    streamlit run dashboard.py

Make sure the backend is already running on http://localhost:8000
(see app.py / README for instructions).

Sections
--------
  1. Metrics bar        — Live Sessions, Average Abandonment Risk, Total
                           Triggered Conversions.
  2. Session Simulator   — manual sliders -> live API call -> risk gauge.
  3. Real-Time Action Stream — auto-generates simulated active sessions,
                           scores them via the API, and surfaces high-risk
                           ones as actionable cards with an
                           "Override & Apply Discount" button.
"""

import random
import time
import uuid
from datetime import datetime
from typing import Dict, Optional, Tuple

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit call.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cart Abandonment Predictor",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_BACKEND_URL = "http://localhost:8000"
MAX_LOG_ENTRIES = 25
MAX_HIGH_RISK_CARDS = 6
AUTO_SIM_INTERVAL_SEC = 3.0

# ---------------------------------------------------------------------------
# Custom styling — dark, modern, "ops dashboard" aesthetic.
# Complements the base dark theme set in .streamlit/config.toml.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #0E1117; }

    h1, h2, h3 { font-weight: 700; letter-spacing: -0.01em; }

    .metric-card {
        background: linear-gradient(145deg, #161B22 0%, #1C2330 100%);
        border: 1px solid #2A3142;
        border-radius: 14px;
        padding: 18px 20px;
        text-align: left;
    }
    .metric-label {
        color: #9AA4B2; font-size: 0.8rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;
    }
    .metric-value { color: #F5F6FA; font-size: 2.0rem; font-weight: 700; line-height: 1.1; }
    .metric-sub { color: #6B7686; font-size: 0.78rem; margin-top: 4px; }

    .session-card {
        background: #161B22;
        border: 1px solid #2A3142;
        border-left: 4px solid #EF4444;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .session-card.applied { border-left-color: #22C55E; opacity: 0.75; }
    .session-card-header {
        display: flex; justify-content: space-between; align-items: center;
        font-size: 0.95rem; font-weight: 700; color: #F5F6FA;
    }
    .session-card-meta { color: #8A93A3; font-size: 0.8rem; margin-top: 4px; }
    .session-card-action {
        color: #FBBF24; font-size: 0.85rem; font-weight: 600; margin-top: 8px;
    }

    .badge {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .badge-high { background: rgba(239,68,68,0.18); color: #F87171; }
    .badge-medium { background: rgba(251,191,36,0.18); color: #FBBF24; }
    .badge-low { background: rgba(34,197,94,0.18); color: #4ADE80; }
    .badge-none { background: rgba(148,163,184,0.18); color: #94A3B8; }

    section[data-testid="stSidebar"] { background-color: #0B0E14; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "session_log" not in st.session_state:
    st.session_state.session_log = []  # list of dicts, most recent first
if "total_sessions_scored" not in st.session_state:
    st.session_state.total_sessions_scored = 0
if "total_triggers_fired" not in st.session_state:
    st.session_state.total_triggers_fired = 0
if "total_overridden" not in st.session_state:
    st.session_state.total_overridden = 0
if "auto_simulate" not in st.session_state:
    st.session_state.auto_simulate = False


# ---------------------------------------------------------------------------
# Backend communication helpers
# ---------------------------------------------------------------------------
def check_backend_health(base_url: str) -> Tuple[bool, Optional[dict]]:
    """Ping the backend's /health endpoint. Returns (is_healthy, payload_or_None)."""
    try:
        resp = requests.get(f"{base_url}/health", timeout=3)
        resp.raise_for_status()
        data = resp.json()
        return bool(data.get("model_loaded")), data
    except requests.exceptions.RequestException:
        return False, None


def call_predict_api(base_url: str, payload: Dict) -> Tuple[bool, Dict]:
    """
    Call POST /api/predict on the backend.

    Returns
    -------
    (success, result_or_error)
        On success: (True, response_json)
        On failure: (False, {"error": "<message>"})
    """
    try:
        resp = requests.post(f"{base_url}/api/predict", json=payload, timeout=5)
        if resp.status_code == 422:
            return False, {"error": f"Validation error: {resp.json().get('detail')}"}
        resp.raise_for_status()
        return True, resp.json()
    except requests.exceptions.ConnectionError:
        return False, {"error": "Could not reach the backend. Is `uvicorn app:app` running on this URL?"}
    except requests.exceptions.Timeout:
        return False, {"error": "Backend request timed out."}
    except requests.exceptions.RequestException as exc:
        return False, {"error": f"Request failed: {exc}"}


def generate_random_session() -> Dict:
    """Produce a plausible random active-session payload for the live simulation stream."""
    cart_count = random.choice([0, 0, 1, 1, 1, 2, 2, 3, 4])
    view_count = random.randint(1, 60)
    return {
        "session_duration_sec": round(random.uniform(15, 2400), 1),
        "total_page_views": float(view_count + cart_count + random.randint(0, 5)),
        "avg_product_price": round(random.uniform(8, 1200), 2),
        "unique_products_viewed": float(random.randint(1, 20)),
        "unique_brands_interacted": float(random.randint(1, 8)),
        "view_count": float(view_count),
        "cart_count": float(cart_count),
    }


def record_session(payload: Dict, result: Dict, source: str) -> None:
    """Append a scored session to the in-memory log and update running counters."""
    entry = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "source": source,
        "payload": payload,
        "probability": result.get("abandonment_probability", 0.0),
        "risk_category": result.get("risk_category", "Unknown"),
        "trigger_action": result.get("trigger_action"),
        "applied": False,
    }
    st.session_state.session_log.insert(0, entry)
    st.session_state.session_log = st.session_state.session_log[:MAX_LOG_ENTRIES]
    st.session_state.total_sessions_scored += 1
    if entry["trigger_action"]:
        st.session_state.total_triggers_fired += 1


def risk_badge(risk_category: str) -> str:
    cls = {
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(risk_category, "badge-none")
    return f'<span class="badge {cls}">{risk_category}</span>'


# ---------------------------------------------------------------------------
# Sidebar — backend connection + about
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Backend Connection")
    base_url = st.text_input("API Base URL", value=DEFAULT_BACKEND_URL).rstrip("/")
    healthy, health_payload = check_backend_health(base_url)
    if healthy:
        st.success("🟢 Connected — model loaded")
    elif health_payload is not None:
        st.warning(f"🟡 Reachable, model not ready: {health_payload.get('model_load_error')}")
    else:
        st.error("🔴 Backend unreachable")

    st.markdown("---")
    st.markdown("### 📊 About")
    st.caption(
        "This dashboard calls the FastAPI backend's `/api/predict` endpoint "
        "for every session — manual and simulated alike — so every score "
        "you see here came from the real trained model."
    )
    if st.button("🗑️ Reset dashboard state"):
        st.session_state.session_log = []
        st.session_state.total_sessions_scored = 0
        st.session_state.total_triggers_fired = 0
        st.session_state.total_overridden = 0
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🛒 Cart Abandonment — Customer Retention Dashboard")
st.caption("Real-time abandonment risk scoring and automated retention triggers.")

# ---------------------------------------------------------------------------
# Metrics bar
# ---------------------------------------------------------------------------
log = st.session_state.session_log
live_sessions = len(log)
avg_risk = sum(e["probability"] for e in log) / live_sessions if live_sessions else 0.0

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f"""<div class="metric-card">
                <div class="metric-label">Live Sessions</div>
                <div class="metric-value">{live_sessions}</div>
                <div class="metric-sub">in current dashboard window</div>
            </div>""",
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f"""<div class="metric-card">
                <div class="metric-label">Average Abandonment Risk</div>
                <div class="metric-value">{avg_risk * 100:.1f}%</div>
                <div class="metric-sub">across tracked sessions</div>
            </div>""",
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f"""<div class="metric-card">
                <div class="metric-label">Total Triggered Conversions</div>
                <div class="metric-value">{st.session_state.total_overridden}</div>
                <div class="metric-sub">{st.session_state.total_triggers_fired} retention triggers fired total</div>
            </div>""",
        unsafe_allow_html=True,
    )

st.markdown("####")  # spacer

# ---------------------------------------------------------------------------
# Main two-column layout: Simulator | Real-Time Action Stream
# ---------------------------------------------------------------------------
col_sim, col_stream = st.columns([0.45, 0.55], gap="large")

# --- LEFT: Interactive Simulator -------------------------------------------
with col_sim:
    st.subheader("🎛️ Session Simulator")
    st.caption("Dial in session metrics and send a live request to the model.")

    duration = st.slider("Session duration (sec)", 0, 3600, 420, step=10)
    total_page_views = st.slider("Total page views", 0, 100, 18)
    avg_price = st.slider("Average product price ($)", 0, 2000, 65)
    unique_products = st.slider("Unique products viewed", 0, 50, 6)
    unique_brands = st.slider("Unique brands interacted", 0, 20, 3)
    view_count = st.slider("View events", 0, 100, 14)
    cart_count = st.slider("Cart-add events", 0, 10, 1)

    if st.button("🔮 Predict Abandonment Risk", type="primary", use_container_width=True):
        payload = {
            "session_duration_sec": float(duration),
            "total_page_views": float(total_page_views),
            "avg_product_price": float(avg_price),
            "unique_products_viewed": float(unique_products),
            "unique_brands_interacted": float(unique_brands),
            "view_count": float(view_count),
            "cart_count": float(cart_count),
        }
        success, result = call_predict_api(base_url, payload)
        if success:
            record_session(payload, result, source="manual")
            st.session_state["last_manual_result"] = result
        else:
            st.error(result.get("error", "Unknown error"))

    last_result = st.session_state.get("last_manual_result")
    if last_result:
        prob = last_result["abandonment_probability"]
        risk = last_result["risk_category"]
        trigger = last_result.get("trigger_action")

        st.markdown("##### Result")
        st.progress(min(max(prob, 0.0), 1.0))
        st.markdown(
            f"**Abandonment probability:** {prob * 100:.1f}%  &nbsp;&nbsp; {risk_badge(risk)}",
            unsafe_allow_html=True,
        )
        if trigger:
            st.warning(f"⚡ Recommended action: **{trigger}**")
        elif risk == "No Cart Activity":
            st.info("No cart activity in this session — abandonment risk is undefined until an item is added to cart.")
        else:
            st.success("No intervention needed for this session.")

# --- RIGHT: Real-Time Action Stream -----------------------------------------
with col_stream:
    st.subheader("🚨 Real-Time Action Stream")
    st.caption("Simulated active sessions, scored live, with retention triggers for high-risk cases.")

    stream_controls = st.columns([0.55, 0.45])
    with stream_controls[0]:
        st.session_state.auto_simulate = st.toggle(
            "🔴 Live auto-simulation", value=st.session_state.auto_simulate
        )
    with stream_controls[1]:
        manual_tick = st.button("➕ Generate session now", use_container_width=True)

    if manual_tick and healthy:
        payload = generate_random_session()
        success, result = call_predict_api(base_url, payload)
        if success:
            record_session(payload, result, source="simulated")

    high_risk_entries = [e for e in st.session_state.session_log if e["risk_category"] == "High"]

    if not high_risk_entries:
        st.info("No high-risk sessions yet. Toggle live simulation or use the simulator on the left.")

    for entry in high_risk_entries[:MAX_HIGH_RISK_CARDS]:
        card_class = "session-card applied" if entry["applied"] else "session-card"
        st.markdown(
            f"""<div class="{card_class}">
                    <div class="session-card-header">
                        <span>Session #{entry['id']}</span>
                        {risk_badge(entry['risk_category'])}
                    </div>
                    <div class="session-card-meta">
                        {entry['timestamp']} &middot; {entry['source']} &middot;
                        risk score {entry['probability'] * 100:.1f}% &middot;
                        cart value ≈ ${entry['payload']['cart_count'] * entry['payload']['avg_product_price']:.0f}
                    </div>
                    <div class="session-card-action">⚡ {entry['trigger_action'] or '—'}</div>
                </div>""",
            unsafe_allow_html=True,
        )
        if not entry["applied"]:
            if st.button("✅ Override & Apply Discount", key=f"override_{entry['id']}"):
                entry["applied"] = True
                st.session_state.total_overridden += 1
                st.rerun()
        else:
            st.caption("✅ Action applied to this session.")

    if st.session_state.auto_simulate and healthy:
        time.sleep(AUTO_SIM_INTERVAL_SEC)
        payload = generate_random_session()
        success, result = call_predict_api(base_url, payload)
        if success:
            record_session(payload, result, source="simulated")
        st.rerun()