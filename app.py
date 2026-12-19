import json
import os
import sqlite3
import time
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from core import (
    amount_percentile as reference_amount_percentile,
    authenticate,
    cost_at as compute_cost_at,
    cost_curve,
    feature_shift,
    make_reference,
    metrics_at,
    risk_tier as compute_risk_tier,
    tier_labels,
    users_from_secrets,
    validate_batch,
)

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Intelligence | Risk Operations",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. DESIGN TOKENS AND THEME
# =========================================================

TEAL = "#2DD4BF"
INDIGO = "#818CF8"
CORAL = "#FF6B7A"
AMBER = "#F5B544"
GREEN = "#3DDC97"
INK = "#EAF0FB"
MUTED = "#8FA0BA"
GRID = "rgba(148,163,184,.10)"

TIER_COLORS = {"Low": GREEN, "Review": AMBER, "High": CORAL}
TIER_ORDER = ["Low", "Review", "High"]

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap');

:root {
    --bg: #070B14;
    --panel: #0E1626;
    --panel-2: #121C30;
    --border: rgba(148, 163, 184, .14);
    --muted: #8FA0BA;
    --text: #EAF0FB;
    --teal: #2DD4BF;
    --indigo: #818CF8;
    --coral: #FF6B7A;
    --amber: #F5B544;
    --green: #3DDC97;
}

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

.stApp {
    background:
        radial-gradient(ellipse at 12% -5%, rgba(45, 212, 191, .10), transparent 34%),
        radial-gradient(ellipse at 95% 0%, rgba(129, 140, 248, .12), transparent 30%),
        var(--bg);
    color: var(--text);
}

.block-container { max-width: 1600px; padding: 1.6rem 2.2rem 3rem 2.2rem; }
header[data-testid="stHeader"] { background: rgba(7, 11, 20, .70); }
#MainMenu, footer { visibility: hidden; }

h1, h2, h3, h4 {
    font-family: 'Sora', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -.4px;
}
p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: #B3C0D4; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A1120 0%, #080E1B 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 10px;
    padding: 9px 12px;
    margin: 3px 0;
    color: #B8C5D9;
    transition: background .2s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(45, 212, 191, .09); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(45, 212, 191, .13);
    color: #FFFFFF;
}

/* Native metrics */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(18, 28, 48, .98), rgba(13, 21, 36, .98));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    min-height: 108px;
}
[data-testid="stMetricLabel"] { color: #9EADC3 !important; font-size: .82rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] {
    color: #F3F7FF !important;
    font-family: 'Sora', sans-serif !important;
    font-size: 1.7rem !important;
    font-weight: 700 !important;
}

/* Panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(16, 26, 44, .96), rgba(12, 20, 34, .96));
    border: 1px solid var(--border);
    border-radius: 16px;
}

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border: 1px solid rgba(45, 212, 191, .32);
    border-radius: 10px;
    background: linear-gradient(105deg, #14857F, #22B7A4);
    color: #04131A !important;
    font-weight: 700;
    min-height: 42px;
    transition: transform .15s ease, border-color .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    border-color: #5BEAD6;
    background: linear-gradient(105deg, #1C9F97, #3FD3C0);
    transform: translateY(-1px);
}

/* Inputs */
.stTextInput input, .stNumberInput input, .stDateInput input, [data-baseweb="select"] > div {
    background: #101B2E !important;
    color: #EAF0FB !important;
    border-color: #27374F !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] {
    background: rgba(16, 27, 46, .72);
    border: 1px dashed #36526B;
    border-radius: 14px;
    padding: 12px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: var(--border) !important; }
div[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 12px; }

/* Brand */
.fi-brand { padding: 8px 6px 22px 6px; }
.fi-brand-mark {
    display: inline-flex; width: 38px; height: 38px;
    align-items: center; justify-content: center;
    border-radius: 12px; color: #06141A; font-size: 22px; font-weight: 800;
    background: linear-gradient(135deg, #4EE3CE, #8E92FF);
    box-shadow: 0 6px 22px rgba(45, 212, 191, .22);
}
.fi-brand-name { color: #F2F6FF; font-family: 'Sora', sans-serif; font-weight: 700; font-size: 19px; margin-top: 12px; }
.fi-brand-sub { color: #7E90AB; font-size: 12px; margin-top: 3px; }
.side-label { color: #6F819C; font-size: 12px; font-weight: 600; margin: 4px 0 6px 2px; }

/* Page header */
.page-head {
    display: flex; justify-content: space-between; align-items: flex-end;
    gap: 16px; flex-wrap: wrap;
    padding: 4px 2px 18px 2px; margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
}
.page-head .crumb { color: #6FE3D2; font-size: 12px; font-weight: 600; }
.page-head h1 { margin: 4px 0 4px 0; font-size: 28px; }
.page-head p { margin: 0; color: #93A4BE; font-size: 13.5px; }
.head-meta { display: flex; gap: 8px; flex-wrap: wrap; }

.chip {
    display: inline-block; padding: 6px 11px; border-radius: 999px;
    border: 1px solid var(--border); color: #AFC0D8;
    background: rgba(148, 163, 184, .07); font-size: 12px; font-weight: 600;
}
.chip.ok { border-color: rgba(61, 220, 151, .28); color: #6BE3B5; background: rgba(61, 220, 151, .08); }
.chip.warn { border-color: rgba(245, 181, 68, .30); color: #F5C86B; background: rgba(245, 181, 68, .08); }
.chip.bad { border-color: rgba(255, 107, 122, .30); color: #FF8F9A; background: rgba(255, 107, 122, .08); }

/* Section headings */
.fi-section { margin: 4px 0 10px 0; }
.fi-section h3 { margin: 0 0 2px 0; font-size: 16px; }
.fi-section p { margin: 0; color: #8394AE; font-size: 12.5px; }
.fi-muted { color: #8798B1; font-size: 12px; }

/* KPI cards */
.kpi {
    position: relative; overflow: hidden;
    background: linear-gradient(150deg, rgba(19, 30, 51, .98), rgba(12, 20, 34, .98));
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px 14px 18px;
    min-height: 138px;
}
.kpi::before {
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
    background: var(--accent, #2DD4BF);
}
.kpi-label { color: #98A9C2; font-size: 12.5px; font-weight: 600; }
.kpi-value {
    font-family: 'Sora', sans-serif; font-size: 29px; font-weight: 700;
    color: #F4F8FF; margin: 6px 0 2px 0; letter-spacing: -.6px;
}
.kpi-foot { color: #7F91AC; font-size: 12px; }
.kpi svg { position: absolute; right: 14px; bottom: 12px; opacity: .9; }

/* Result cards */
.verdict { border-radius: 16px; padding: 20px 22px; }
.verdict.risk { border: 1px solid rgba(255, 107, 122, .30); background: linear-gradient(135deg, rgba(111, 34, 53, .30), rgba(22, 24, 44, .92)); }
.verdict.safe { border: 1px solid rgba(61, 220, 151, .28); background: linear-gradient(135deg, rgba(20, 91, 77, .26), rgba(17, 30, 46, .92)); }
.verdict .status { font-size: 12px; font-weight: 700; }
.verdict .title { font-family: 'Sora', sans-serif; font-size: 22px; font-weight: 700; color: #F4F7FF; margin: 6px 0 4px 0; }
.verdict .text { color: #AEBDD3; font-size: 13px; }

/* Stat rows */
.stat-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 0; border-bottom: 1px solid rgba(148, 163, 184, .10); font-size: 13.5px;
}
.stat-row:last-child { border-bottom: none; }
.stat-row span:first-child { color: #8FA0BA; }
.stat-row span:last-child { color: #EAF0FB; font-weight: 600; }

/* Tier bar */
.tierbar { position: relative; display: flex; height: 12px; border-radius: 999px; overflow: visible; margin: 14px 0 6px 0; }
.tierbar div.seg:first-child { border-radius: 999px 0 0 999px; }
.tierbar div.seg:nth-child(3) { border-radius: 0 999px 999px 0; }
.tierbar .marker {
    position: absolute; top: -6px; width: 4px; height: 24px; border-radius: 3px;
    background: #FFFFFF; box-shadow: 0 0 0 3px rgba(7, 11, 20, .85);
}
.tierlegend { display: flex; justify-content: space-between; color: #7F91AC; font-size: 11.5px; }

/* Empty state */
.empty {
    text-align: center; padding: 46px 20px;
    border: 1px dashed #2C405A; border-radius: 16px;
    background: rgba(16, 27, 46, .5);
}
.empty h3 { margin: 0 0 6px 0; font-size: 18px; }
.empty p { margin: 0; color: #8FA0BA; font-size: 13.5px; }

[data-testid="stPlotlyChart"] { border-radius: 12px; }
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================
# 3. SMALL HELPERS (version-safe widgets, HTML rendering)
# =========================================================


def _streamlit_version():
    parts = []
    for piece in st.__version__.split(".")[:2]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


NEW_WIDTH_API = _streamlit_version() >= (1, 50)


def wide(fn, *args, **kwargs):
    """Call a Streamlit widget so it fills its container on old and new versions."""
    if NEW_WIDTH_API:
        try:
            return fn(*args, width="stretch", **kwargs)
        except TypeError:
            pass
    return fn(*args, use_container_width=True, **kwargs)


def md(html):
    """Render HTML safely (strips indentation so Markdown never treats it as code)."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def show_plot(fig, key):
    wide(st.plotly_chart, fig, key=key)


def show_table(data, **kwargs):
    wide(st.dataframe, data, hide_index=True, **kwargs)


# =========================================================
# 4. LOGIN AUTHENTICATION
# =========================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    left, center, right = st.columns([1, 1.1, 1])
    with center:
        md(
            """
            <div style="text-align:center; padding:56px 0 22px 0;">
                <div class="fi-brand-mark" style="margin:auto;">◈</div>
                <div style="font-family:'Sora';font-size:28px;font-weight:700;color:#F2F6FF;margin-top:17px;">
                    Fraud Intelligence
                </div>
                <div class="fi-muted" style="margin-top:5px;font-size:13px;">
                    Secure risk operations portal
                </div>
            </div>
            """
        )

        with st.container(border=True):
            st.markdown("### Welcome back")
            st.caption("Sign in to access transaction monitoring.")
            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = wide(st.form_submit_button, "Sign in to workspace")

            if submitted:
                now = time.time()
                if now < st.session_state.get("locked_until", 0):
                    st.error("Too many failed attempts. Please wait a minute and try again.")
                else:
                    try:
                        users = users_from_secrets(st.secrets)
                    except Exception:
                        users = {}
                    if not users:
                        st.error("Login settings are missing. Check .streamlit/secrets.toml.")
                    else:
                        role = authenticate(username.strip(), password, users)
                        if role:
                            st.session_state.authenticated = True
                            st.session_state.username = username.strip()
                            st.session_state.role = role
                            st.session_state.failed_logins = 0
                            st.rerun()
                        else:
                            failed = st.session_state.get("failed_logins", 0) + 1
                            st.session_state.failed_logins = failed
                            if failed >= 5:
                                st.session_state.locked_until = now + 60
                                st.session_state.failed_logins = 0
                            st.error("Invalid username or password.")

            md('<div class="fi-muted" style="text-align:center;margin-top:10px;">Protected dashboard access</div>')
    st.stop()

# =========================================================
# 5. FILE PATHS AND MODEL
# =========================================================

MODEL_PATH = "models/fraud_model.pkl"
THRESHOLD_PATH = "models/threshold.pkl"
DATA_PATH = "data/creditcard_cleaned.csv"
DATABASE_PATH = "fraud_history.db"
REFERENCE_PATH = "models/reference.json"
TEST_PATH = "data/test_set.csv"
METRICS_PATH = "models/metrics.json"


@st.cache_resource
def load_model():
    loaded_model = joblib.load(MODEL_PATH)
    loaded_threshold = joblib.load(THRESHOLD_PATH)
    return loaded_model, float(loaded_threshold)


model, threshold = load_model()
THRESHOLD_PCT = threshold * 100


def _chosen_model_name():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH) as handle:
                return json.load(handle).get("chosen_model", "Random Forest")
        except Exception:
            pass
    return "Random Forest"


MODEL_NAME = _chosen_model_name()


@st.cache_data
def read_reference_json(path, modified_time):
    with open(path) as handle:
        return json.load(handle)


@st.cache_data
def reference_from_csv(path, modified_time):
    return make_reference(pd.read_csv(path))


def load_reference():
    """Prefer the small models/reference.json; fall back to the full CSV if it is available."""
    if os.path.exists(REFERENCE_PATH):
        return read_reference_json(REFERENCE_PATH, os.path.getmtime(REFERENCE_PATH))
    if os.path.exists(DATA_PATH):
        return reference_from_csv(DATA_PATH, os.path.getmtime(DATA_PATH))
    return None


reference = load_reference()
if reference is None:
    st.error("Reference data not found. Run `python train.py` once, then restart the app.")
    st.stop()

feature_names = reference["features"]
BASELINE_FRAUD_RATE = float(reference["fraud_rate_pct"])


@st.cache_data
def read_test_file(path, modified_time):
    return pd.read_csv(path)


def load_test_data():
    # Not cached when the file is missing, so a newly created test set is picked up on the next rerun.
    if os.path.exists(TEST_PATH):
        return read_test_file(TEST_PATH, os.path.getmtime(TEST_PATH))
    return None


test_df = load_test_data()

# =========================================================
# 6. DATABASE
# =========================================================


def create_database():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_amount REAL,
                fraud_probability REAL,
                prediction TEXT,
                analyzed_at TEXT
            )
            """
        )
        columns = [row[1] for row in conn.execute("PRAGMA table_info(predictions)")]
        if "analyst" not in columns:
            conn.execute("ALTER TABLE predictions ADD COLUMN analyst TEXT")


create_database()

# =========================================================
# 7. PREDICTION, RISK TIERS AND STORAGE
# =========================================================


def predict_transactions(data):
    probabilities = model.predict_proba(data[feature_names])[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = data[["Time", "Amount"]].copy()
    results["Fraud Probability (%)"] = (probabilities * 100).round(2)
    results["Prediction"] = ["Fraud" if value == 1 else "Genuine" for value in predictions]
    return results


def risk_tier(probability_pct):
    return compute_risk_tier(probability_pct, THRESHOLD_PCT)


def add_tiers(frame, column):
    frame = frame.copy()
    frame["Risk tier"] = tier_labels(frame[column], THRESHOLD_PCT)
    return frame


def current_analyst():
    return st.session_state.get("username", "unknown")


def save_prediction(amount, probability, prediction):
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions
            (transaction_amount, fraud_probability, prediction, analyzed_at, analyst)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                float(amount),
                float(probability),
                prediction,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                current_analyst(),
            ),
        )


def save_predictions(results):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = list(
        zip(
            results["Amount"].astype(float).tolist(),
            results["Fraud Probability (%)"].astype(float).tolist(),
            results["Prediction"].tolist(),
            [now] * len(results),
            [current_analyst()] * len(results),
        )
    )
    if records:
        with sqlite3.connect(DATABASE_PATH) as conn:
            conn.executemany(
                """
                INSERT INTO predictions
                (transaction_amount, fraud_probability, prediction, analyzed_at, analyst)
                VALUES (?, ?, ?, ?, ?)
                """,
                records,
            )


def get_history():
    with sqlite3.connect(DATABASE_PATH) as conn:
        history = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    if not history.empty:
        history["prediction"] = history["prediction"].str.upper()
        history["analyzed_at"] = pd.to_datetime(history["analyzed_at"], errors="coerce")
    return history


# =========================================================
# 8. SHAP EXPLANATION
# =========================================================


@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(model)


explainer = load_explainer()


def extract_shap_values(shap_values):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])[0]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[0, :, 1] if arr.shape[-1] > 1 else arr[0, :, 0]
    return arr[0]


def show_shap_explanation(transaction, key_prefix="shap"):
    section_heading("Model explanation", "Which input features influenced this prediction")
    try:
        transaction_df = pd.DataFrame([transaction[feature_names].values], columns=feature_names).astype(float)
        values = extract_shap_values(explainer.shap_values(transaction_df))

        explanation = pd.DataFrame({"Feature": feature_names, "SHAP Value": values})
        explanation["Direction"] = np.where(
            explanation["SHAP Value"] > 0, "Towards fraud", "Away from fraud"
        )
        explanation["Magnitude"] = explanation["SHAP Value"].abs()
        top = explanation.nlargest(10, "Magnitude").sort_values("SHAP Value")

        chart_col, table_col = st.columns([1.5, 1], gap="large")

        with chart_col:
            with st.container(border=True):
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=top["SHAP Value"],
                        y=top["Feature"],
                        orientation="h",
                        marker_color=[CORAL if v > 0 else TEAL for v in top["SHAP Value"]],
                        hovertemplate="%{y}<br>SHAP value: %{x:.4f}<extra></extra>",
                    )
                )
                style_fig(fig, 360)
                fig.update_layout(xaxis_title="SHAP contribution", yaxis_title="", showlegend=False)
                show_plot(fig, f"{key_prefix}_chart")

        with table_col:
            with st.container(border=True):
                st.markdown('<div class="fi-section"><h3>Top drivers</h3></div>', unsafe_allow_html=True)
                ranked = top.sort_values("Magnitude", ascending=False)[
                    ["Feature", "SHAP Value", "Direction"]
                ]
                show_table(
                    ranked,
                    column_config={
                        "SHAP Value": st.column_config.NumberColumn(format="%.4f"),
                    },
                )

        st.caption(
            "Positive SHAP values push the model output towards fraud; negative values push it away. "
            "These are model contributions, not causal proof."
        )
    except Exception as error:
        st.warning(f"SHAP explanation could not be generated: {error}")


# =========================================================
# 8b. TEST-SET EVALUATION HELPERS
# =========================================================


@st.cache_data(show_spinner="Scoring the held-out test set...")
def test_scores():
    probabilities = model.predict_proba(test_df[feature_names])[:, 1]
    return test_df["Class"].to_numpy().astype(int), probabilities


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as handle:
            return json.load(handle)
    return None


@st.cache_data(show_spinner="Computing global SHAP values...")
def global_shap():
    frauds = test_df[test_df["Class"] == 1]
    genuine = test_df[test_df["Class"] == 0]
    sample = pd.concat(
        [
            frauds.sample(min(100, len(frauds)), random_state=7),
            genuine.sample(min(200, len(genuine)), random_state=7),
        ]
    )
    raw = explainer.shap_values(sample[feature_names])
    if isinstance(raw, list):
        values = np.asarray(raw[1])
    else:
        values = np.asarray(raw)
        if values.ndim == 3:
            values = values[:, :, 1] if values.shape[-1] > 1 else values[:, :, 0]
    return pd.Series(np.abs(values).mean(axis=0), index=feature_names).sort_values(ascending=False)


# =========================================================
# 9. REUSABLE UI HELPERS
# =========================================================


def section_heading(title, subtitle=None):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    md(f'<div class="fi-section"><h3>{title}</h3>{sub}</div>')


def style_fig(fig, height=320):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#AEBBD0"),
        margin=dict(l=12, r=12, t=24, b=12),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#AEBBD0")),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
    )
    return fig


def page_header(title, subtitle, section):
    md(
        f"""
        <div class="page-head">
            <div>
                <div class="crumb">Risk operations / {section}</div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            <div class="head-meta">
                <span class="chip ok">● Model active</span>
                <span class="chip">Threshold {threshold:.2f}</span>
                <span class="chip">{datetime.now().strftime('%d %b %Y')}</span>
            </div>
        </div>
        """
    )


def sparkline(values, color):
    if len(values) < 2 or max(values) == min(values):
        return ""
    width, height = 110, 34
    low, high = min(values), max(values)
    step = width / (len(values) - 1)
    points = " ".join(
        f"{i * step:.1f},{height - 3 - (v - low) / (high - low) * (height - 6):.1f}"
        for i, v in enumerate(values)
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{points}"/></svg>'
    )


def kpi_card(label, value, foot, accent=TEAL, spark=""):
    return f"""
    <div class="kpi" style="--accent:{accent};">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-foot">{foot}</div>
        {spark}
    </div>
    """


def daily_series(frame, days=14):
    if frame.empty:
        return [0] * days
    dated = frame.dropna(subset=["analyzed_at"])
    counts = dated.groupby(dated["analyzed_at"].dt.date).size()
    index = pd.date_range(end=datetime.now().date(), periods=days).date
    return [int(counts.get(day, 0)) for day in index]


def gauge_figure(value, axis_max, bar_color, steps=None, marker=None, height=270):
    gauge = {
        "axis": {"range": [0, axis_max], "tickcolor": "#52627C", "tickfont": {"color": "#8FA0BA", "size": 11}},
        "bar": {"color": bar_color, "thickness": 0.26},
        "bgcolor": "rgba(0,0,0,0)",
        "borderwidth": 0,
        "steps": steps or [{"range": [0, axis_max], "color": "rgba(148,163,184,.10)"}],
    }
    if marker is not None:
        gauge["threshold"] = {"line": {"color": "#FFFFFF", "width": 3}, "thickness": 0.9, "value": marker}
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "font": {"size": 38, "color": INK, "family": "Sora"}, "valueformat": ".2f" if value >= 0.01 or value == 0 else ".4f"},
            gauge=gauge,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#AEBBD0"),
        height=height,
        margin=dict(l=24, r=24, t=18, b=6),
    )
    return fig


def tier_steps():
    return [
        {"range": [0, THRESHOLD_PCT * 0.5], "color": "rgba(61,220,151,.28)"},
        {"range": [THRESHOLD_PCT * 0.5, THRESHOLD_PCT], "color": "rgba(245,181,68,.30)"},
        {"range": [THRESHOLD_PCT, 100], "color": "rgba(255,107,122,.34)"},
    ]


def tier_chip(tier):
    css = {"Low": "ok", "Review": "warn", "High": "bad"}[tier]
    return f'<span class="chip {css}">{tier} risk</span>'


def probability_histogram(frame, probability_col, group_col, key, height=300):
    fig = px.histogram(
        frame,
        x=probability_col,
        color=group_col,
        nbins=25,
        range_x=[0, 100],
        barmode="overlay",
        opacity=0.82,
        color_discrete_map={"FRAUD": CORAL, "GENUINE": TEAL, "Fraud": CORAL, "Genuine": TEAL},
    )
    style_fig(fig, height)
    fig.add_vline(x=THRESHOLD_PCT, line_dash="dash", line_color="#FFFFFF", line_width=1.5)
    fig.update_layout(
        legend_title_text="",
        xaxis_title="Fraud probability (%)",
        yaxis_title="Transactions",
        bargap=0.05,
    )
    return fig


def tier_donut(counts, center_label, height=300):
    labels = [t for t in TIER_ORDER]
    values = [int(counts.get(t, 0)) for t in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.72,
            sort=False,
            marker=dict(colors=[TIER_COLORS[t] for t in labels], line=dict(color="#0E1626", width=3)),
            textinfo="none",
            hovertemplate="%{label}: %{value:,}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#B8C5D9"),
        height=height,
        margin=dict(l=5, r=5, t=10, b=5),
        legend=dict(orientation="h", y=-0.05, x=0.18, font=dict(color="#B8C5D9")),
        annotations=[
            dict(
                text=f"<b>{sum(values):,}</b><br><span style='font-size:11px'>{center_label}</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=22, color="#F2F6FF"),
            )
        ],
    )
    return fig


RESULT_COLUMNS = {
    "Fraud Probability (%)": st.column_config.ProgressColumn(
        "Fraud probability (%)", min_value=0, max_value=100, format="%.2f"
    ),
    "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
}

# =========================================================
# 10. SIDEBAR NAVIGATION
# =========================================================

NAV_OVERVIEW = "◫  Overview"
NAV_ANALYZE = "⌕  Analyze transaction"
NAV_BATCH = "⇧  Batch analysis"
NAV_PERFORMANCE = "◎  Model performance"
NAV_COST = "⚖  Cost simulator"
NAV_HISTORY = "▤  Audit history"

with st.sidebar:
    md(
        """
        <div class="fi-brand">
            <div class="fi-brand-mark">◈</div>
            <div class="fi-brand-name">Fraud Intelligence</div>
            <div class="fi-brand-sub">Risk operations platform</div>
        </div>
        """
    )

    md('<div class="side-label">Workspace</div>')
    mode = st.radio(
        "Navigation",
        [NAV_OVERVIEW, NAV_ANALYZE, NAV_BATCH, NAV_PERFORMANCE, NAV_COST, NAV_HISTORY],
        label_visibility="collapsed",
    )

    st.divider()
    md('<div class="side-label">Model configuration</div>')
    st.markdown(f"**{MODEL_NAME}**")
    st.caption(f"Decision threshold · {threshold:.2f}")
    st.caption(f"{len(feature_names)} input features")
    st.caption(
        "Demo samples · held-out test split" if test_df is not None
        else "Demo samples · full dataset (run train_model.py)"
    )
    md('<span class="chip ok">● Model loaded</span>')
    st.divider()

    st.caption(
        f"Signed in as {st.session_state.get('username', 'user')} · "
        f"{st.session_state.get('role', 'analyst')}"
    )
    if wide(st.button, "↪  Log out"):
        for key in ("authenticated", "username", "role"):
            st.session_state.pop(key, None)
        st.rerun()

    md(
        """
        <div style="color:#6F819C;font-size:11px;line-height:1.7;margin-top:20px;">
        Fraud Intelligence<br>Transaction risk monitoring<br>Academic demonstration
        </div>
        """
    )

# =========================================================
# 11. SAMPLE TRANSACTION DATA
# =========================================================

sample_data = None
if test_df is not None:
    sample_source = test_df
    sample_data = (
        sample_source.groupby("Class")
        .sample(n=min(10, sample_source["Class"].value_counts().min()), random_state=42)
        .reset_index(drop=True)
    )
    sample_data["Sample ID"] = [
        f"Transaction {i + 1}  ·  {'fraud' if int(label) == 1 else 'genuine'} in dataset"
        for i, label in enumerate(sample_data["Class"])
    ]

# =========================================================
# 12. OVERVIEW DASHBOARD
# =========================================================

if mode == NAV_OVERVIEW:
    page_header(
        "Fraud monitoring dashboard",
        "Track analyzed transactions, fraud alerts and risk activity in one place.",
        "Overview",
    )

    history = get_history()

    if history.empty:
        md(
            """
            <div class="empty">
                <h3>No transactions analyzed yet</h3>
                <p>Run a sample in <b>Analyze transaction</b> or upload a file in <b>Batch analysis</b>. Results appear here.</p>
            </div>
            """
        )
    else:
        history = add_tiers(history, "fraud_probability")
        total_transactions = len(history)
        fraud_df = history[history["prediction"] == "FRAUD"]
        genuine_df = history[history["prediction"] == "GENUINE"]
        fraud_count = len(fraud_df)
        genuine_count = len(genuine_df)
        fraud_rate = fraud_count / total_transactions * 100 if total_transactions else 0.0
        amount_flagged = float(fraud_df["transaction_amount"].sum())
        avg_risk = float(history["fraud_probability"].mean())

        today = datetime.now().date()
        dated = history.dropna(subset=["analyzed_at"])
        analyzed_today = int((dated["analyzed_at"].dt.date == today).sum())
        fraud_today = int(((dated["analyzed_at"].dt.date == today) & (dated["prediction"] == "FRAUD")).sum())

        k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
        with k1:
            md(kpi_card("Total analyzed", f"{total_transactions:,}", f"{analyzed_today:,} added today", TEAL,
                        sparkline(daily_series(history), TEAL)))
        with k2:
            md(kpi_card("Fraud alerts", f"{fraud_count:,}", f"{fraud_today:,} raised today", CORAL,
                        sparkline(daily_series(fraud_df), CORAL)))
        with k3:
            md(kpi_card("Fraud rate", f"{fraud_rate:.2f}%", f"Dataset baseline {BASELINE_FRAUD_RATE:.2f}%", AMBER))
        with k4:
            md(kpi_card("Amount flagged", f"{amount_flagged:,.0f}", f"Across {fraud_count:,} alerts", INDIGO))
        with k5:
            md(kpi_card("Average risk score", f"{avg_risk:.1f}%", f"{genuine_count:,} cleared as genuine", GREEN))

        st.caption("History includes demo runs from the sample picker and uploaded files, so rates here are not real-world fraud rates.")
        st.write("")

        trend_col, gauge_col = st.columns([1.8, 1], gap="large")

        with trend_col:
            with st.container(border=True):
                section_heading("Analysis activity", "Daily volume with fraud rate")
                if not dated.empty:
                    daily = (
                        dated.assign(Date=dated["analyzed_at"].dt.date)
                        .groupby(["Date", "prediction"])
                        .size()
                        .unstack(fill_value=0)
                        .reindex(columns=["GENUINE", "FRAUD"], fill_value=0)
                        .reset_index()
                    )
                    daily["Date"] = daily["Date"].astype(str)
                    daily["Rate"] = daily["FRAUD"] / (daily["FRAUD"] + daily["GENUINE"]).replace(0, np.nan) * 100

                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    fig.add_trace(go.Bar(x=daily["Date"], y=daily["GENUINE"], name="Genuine",
                                         marker_color=TEAL), secondary_y=False)
                    fig.add_trace(go.Bar(x=daily["Date"], y=daily["FRAUD"], name="Fraud",
                                         marker_color=CORAL), secondary_y=False)
                    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Rate"], name="Fraud rate (%)",
                                             mode="lines+markers", line=dict(color=AMBER, width=2.5),
                                             marker=dict(size=7)), secondary_y=True)
                    style_fig(fig, 320)
                    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.12, x=0),
                                      xaxis_type="category")
                    fig.update_yaxes(title_text="Transactions", secondary_y=False)
                    fig.update_yaxes(title_text="Fraud rate (%)", secondary_y=True, showgrid=False,
                                     rangemode="tozero")
                    show_plot(fig, "ov_trend")
                else:
                    st.caption("Date information is not available for the saved records.")

        with gauge_col:
            with st.container(border=True):
                section_heading("Fraud rate monitor", "Share of analyzed transactions flagged")
                axis_max = float(max(5, min(100, np.ceil(max(fraud_rate, BASELINE_FRAUD_RATE) * 1.5))))
                gauge_color = CORAL if fraud_rate > BASELINE_FRAUD_RATE * 2 and fraud_rate > 0 else TEAL
                show_plot(
                    gauge_figure(fraud_rate, axis_max, gauge_color, marker=BASELINE_FRAUD_RATE, height=280),
                    "ov_gauge",
                )
                st.caption("White marker shows the fraud rate of the reference dataset.")

        dist_col, tier_col, status_col = st.columns([1.4, 1, 1], gap="large")

        with dist_col:
            with st.container(border=True):
                section_heading("Risk score distribution", "Dashed line marks the decision threshold")
                show_plot(probability_histogram(history, "fraud_probability", "prediction", "ov_hist"), "ov_hist")

        with tier_col:
            with st.container(border=True):
                section_heading("Risk breakdown", "Records by risk tier")
                tier_counts = history["Risk tier"].value_counts()
                show_plot(tier_donut(tier_counts, "records"), "ov_tiers")

        with status_col:
            with st.container(border=True):
                section_heading("Model status", "Current prediction setup")
                md(
                    f"""
                    <div class="stat-row"><span>Model</span><span>{MODEL_NAME}</span></div>
                    <div class="stat-row"><span>Decision threshold</span><span>{threshold:.4f}</span></div>
                    <div class="stat-row"><span>Input features</span><span>{len(feature_names)}</span></div>
                    <div class="stat-row"><span>Reference records</span><span>{reference['n_rows']:,}</span></div>
                    <div class="stat-row"><span>Review band</span><span>{THRESHOLD_PCT * 0.5:.0f}% to {THRESHOLD_PCT:.0f}%</span></div>
                    <div class="stat-row"><span>Status</span><span style="color:#6BE3B5;">● Active</span></div>
                    """
                )

        with st.container(border=True):
            section_heading("Recent alerts", "Most recent fraud alerts, newest first")
            recent = history[history["prediction"] == "FRAUD"].head(10).rename(
                columns={
                    "id": "ID",
                    "transaction_amount": "Amount",
                    "fraud_probability": "Fraud Probability (%)",
                    "prediction": "Decision",
                    "analyzed_at": "Analyzed at",
                    "analyst": "Analyst",
                }
            )
            if recent.empty:
                st.caption("No fraud alerts have been raised yet.")
            else:
                recent["Analyst"] = recent["Analyst"].fillna("n/a")
                show_table(
                    recent[["ID", "Amount", "Fraud Probability (%)", "Risk tier", "Decision", "Analyst", "Analyzed at"]],
                    column_config=RESULT_COLUMNS,
                )

# =========================================================
# 13. SINGLE TRANSACTION ANALYSIS
# =========================================================

elif mode == NAV_ANALYZE:
    page_header(
        "Analyze a transaction",
        "Select a sample transaction, score its fraud risk and inspect the model's reasoning.",
        "Transaction analysis",
    )

    if test_df is None:
        md(
            """
            <div class="empty">
                <h3>Test set not found</h3>
                <p>Run <b>python train.py</b> once. Demo transactions are drawn from the held-out test set it creates.</p>
            </div>
            """
        )
        st.stop()

    pick_col, run_col = st.columns([2.4, 1], gap="medium", vertical_alignment="bottom")
    with pick_col:
        selected_sample = st.selectbox("Transaction sample", sample_data["Sample ID"].tolist())
    transaction = sample_data[sample_data["Sample ID"] == selected_sample].iloc[0]
    with run_col:
        run_clicked = wide(st.button, "Run risk analysis")

    amount_percentile = reference_amount_percentile(reference, transaction["Amount"])

    a, b, c, d = st.columns(4, gap="medium")
    a.metric("Transaction amount", f"{transaction['Amount']:.2f}")
    b.metric("Elapsed time", f"{transaction['Time']:.0f} sec")
    c.metric("Amount percentile", f"{amount_percentile:.0f}th")
    d.metric("Model", MODEL_NAME)

    if run_clicked:
        input_data = pd.DataFrame([transaction[feature_names].values], columns=feature_names).astype(float)
        results = predict_transactions(input_data)
        probability = float(results.iloc[0]["Fraud Probability (%)"])
        prediction = results.iloc[0]["Prediction"]
        raw_probability = float(model.predict_proba(input_data[feature_names])[0, 1] * 100)

        st.session_state["last_sample_result"] = {
            "sample_id": selected_sample,
            "probability": probability,
            "raw_probability": raw_probability,
            "prediction": prediction,
            "transaction": transaction,
        }
        save_prediction(transaction["Amount"], probability, prediction)
        st.toast(f"Analysis complete: {prediction}")

    result_state = st.session_state.get("last_sample_result")

    if result_state and result_state["sample_id"] == selected_sample:
        probability = result_state["raw_probability"]
        prediction = result_state["prediction"]
        tier = risk_tier(probability)
        is_fraud = prediction == "Fraud"
        margin = probability - THRESHOLD_PCT

        st.write("")
        col_gauge, col_verdict = st.columns([1, 1.15], gap="large")

        with col_gauge:
            with st.container(border=True):
                section_heading("Fraud probability", "White marker shows the decision threshold")
                show_plot(
                    gauge_figure(probability, 100, CORAL if is_fraud else TEAL,
                                 steps=tier_steps(), marker=THRESHOLD_PCT, height=290),
                    "an_gauge",
                )

        with col_verdict:
            if is_fraud:
                md(
                    f"""
                    <div class="verdict risk">
                        <div class="status" style="color:#FF8F9A;">● High risk alert</div>
                        <div class="title">Potentially fraudulent</div>
                        <div class="text">The model classified this transaction as fraud with {probability:.4f}% probability.</div>
                    </div>
                    """
                )
            else:
                md(
                    f"""
                    <div class="verdict safe">
                        <div class="status" style="color:#6BE3B5;">● Low risk result</div>
                        <div class="title">Genuine transaction</div>
                        <div class="text">The model classified this transaction as genuine, with {probability:.4f}% fraud probability.</div>
                    </div>
                    """
                )

            st.write("")
            with st.container(border=True):
                section_heading("Risk breakdown", "Where this score sits against the decision bands")
                low_w = THRESHOLD_PCT * 0.5
                mid_w = THRESHOLD_PCT - low_w
                high_w = max(100 - THRESHOLD_PCT, 0)
                marker_left = min(max(probability, 0), 100)
                md(
                    f"""
                    <div class="tierbar">
                        <div class="seg" style="width:{low_w}%;background:{GREEN};"></div>
                        <div class="seg" style="width:{mid_w}%;background:{AMBER};"></div>
                        <div class="seg" style="width:{high_w}%;background:{CORAL};"></div>
                        <div class="marker" style="left:calc({marker_left}% - 2px);"></div>
                    </div>
                    <div class="tierlegend"><span>0% Low</span><span>{low_w:.0f}% Review</span><span>{THRESHOLD_PCT:.0f}% High</span></div>
                    <div class="stat-row" style="margin-top:10px;"><span>Risk tier</span><span>{tier_chip(tier)}</span></div>
                    <div class="stat-row"><span>Fraud probability</span><span>{probability:.4f}%</span></div>
                    <div class="stat-row"><span>Decision threshold</span><span>{THRESHOLD_PCT:.2f}%</span></div>
                    <div class="stat-row"><span>Margin to threshold</span><span>{margin:+.2f} pts</span></div>
                    <div class="stat-row"><span>Amount versus reference data</span><span>{amount_percentile:.0f}th percentile</span></div>
                    """
                )
                if "Class" in result_state["transaction"].index:
                    actual = "Fraud" if int(result_state["transaction"]["Class"]) == 1 else "Genuine"
                    verdict = "matches" if actual == prediction else "differs from"
                    st.caption(f"Reference label: {actual}. The model decision {verdict} the label.")

        show_shap_explanation(result_state["transaction"], key_prefix="an_shap")

# =========================================================
# 14. BATCH ANALYSIS
# =========================================================

elif mode == NAV_BATCH:
    page_header(
        "Analyze transaction file",
        "Upload a CSV to score many transactions in one run, then review and export the results.",
        "Batch analysis",
    )

    up_col, help_col = st.columns([2, 1], gap="large")
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload transaction data",
            type=["csv"],
            help="The file must contain Time, V1–V28 and Amount columns.",
        )
    with help_col:
        with st.container(border=True):
            st.markdown("**File requirements**")
            st.caption(
                f"CSV with {len(feature_names)} numeric columns: Time, V1–V28 and Amount. "
                "A Class column is allowed and ignored."
            )
            template = pd.DataFrame(columns=feature_names).to_csv(index=False).encode("utf-8")
            wide(st.download_button, "Download blank template", data=template,
                 file_name="transaction_template.csv", mime="text/csv")

    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
            signature = f"{uploaded_file.name}:{uploaded_file.size}"

            c1, c2, c3 = st.columns(3, gap="medium")
            c1.metric("Rows detected", f"{len(uploaded_data):,}")
            c2.metric("Columns", f"{len(uploaded_data.columns)}")
            c3.metric("File", uploaded_file.name)

            with st.expander("Preview uploaded data", expanded=False):
                show_table(uploaded_data.head(8))

            clean_candidate, validation_errors = validate_batch(uploaded_data, feature_names)

            if validation_errors:
                for message in validation_errors:
                    st.error(message)
            else:
                st.success("Validation passed. The file is ready to analyze.")
                clean_data = clean_candidate.copy()

                with st.expander("Data drift check", expanded=False):
                    if len(clean_data) < 30:
                        st.caption("Upload at least 30 rows for a meaningful drift check.")
                    else:
                        shift = feature_shift(clean_data, reference)
                        worst = shift.head(5)
                        if len(worst) and worst.iloc[0] > 0.5:
                            st.warning(
                                f"{int((shift > 0.5).sum())} feature(s) have an average more than 0.5 "
                                "standard deviations away from the training data. Predictions may be less reliable."
                            )
                        else:
                            st.success("Feature averages are close to the training data.")
                        show_table(
                            worst.rename("Shift (std dev)").rename_axis("Feature").reset_index(),
                            column_config={"Shift (std dev)": st.column_config.NumberColumn(format="%.2f")},
                        )

                if wide(st.button, "Analyze all transactions"):
                    with st.spinner("Scoring transactions..."):
                        batch_results = predict_transactions(clean_data)
                        save_predictions(batch_results)
                    st.session_state["last_batch_results"] = batch_results
                    st.session_state["last_batch_signature"] = signature

                results = st.session_state.get("last_batch_results")

                if results is not None and st.session_state.get("last_batch_signature") == signature:
                    results = add_tiers(results, "Fraud Probability (%)")
                    results.insert(0, "Row", np.arange(1, len(results) + 1))

                    total = len(results)
                    fraud_count = int((results["Prediction"] == "Fraud").sum())
                    genuine_count = int((results["Prediction"] == "Genuine").sum())
                    fraud_rate = fraud_count / total * 100 if total else 0
                    flagged_amount = float(results.loc[results["Prediction"] == "Fraud", "Amount"].sum())
                    review_count = int((results["Risk tier"] == "Review").sum())

                    st.success("Batch analysis completed and saved to audit history.")

                    x1, x2, x3, x4, x5 = st.columns(5, gap="medium")
                    with x1:
                        md(kpi_card("Total processed", f"{total:,}", "Rows scored", TEAL))
                    with x2:
                        md(kpi_card("Fraud alerts", f"{fraud_count:,}", f"{fraud_rate:.2f}% of file", CORAL))
                    with x3:
                        md(kpi_card("Genuine", f"{genuine_count:,}", "Cleared by the model", GREEN))
                    with x4:
                        md(kpi_card("Needs review", f"{review_count:,}", "Below threshold, elevated score", AMBER))
                    with x5:
                        md(kpi_card("Amount flagged", f"{flagged_amount:,.0f}", "Sum of fraud alerts", INDIGO))

                    st.write("")
                    d1, d2, d3 = st.columns([1.5, 1, 1.2], gap="large")

                    with d1:
                        with st.container(border=True):
                            section_heading("Risk score distribution", "Dashed line marks the decision threshold")
                            show_plot(
                                probability_histogram(results, "Fraud Probability (%)", "Prediction", "b_hist"),
                                "b_hist",
                            )
                    with d2:
                        with st.container(border=True):
                            section_heading("Risk breakdown", "Records by risk tier")
                            show_plot(tier_donut(results["Risk tier"].value_counts(), "records"), "b_tiers")
                    with d3:
                        with st.container(border=True):
                            section_heading("Amount versus risk", "Each point is a transaction")
                            plot_data = results if total <= 4000 else results.sample(4000, random_state=1)
                            scatter = px.scatter(
                                plot_data,
                                x="Amount",
                                y="Fraud Probability (%)",
                                color="Prediction",
                                color_discrete_map={"Fraud": CORAL, "Genuine": TEAL},
                                opacity=0.75,
                            )
                            style_fig(scatter, 300)
                            scatter.add_hline(y=THRESHOLD_PCT, line_dash="dash", line_color="#FFFFFF", line_width=1.2)
                            scatter.update_layout(legend_title_text="")
                            show_plot(scatter, "b_scatter")

                    with st.container(border=True):
                        section_heading("Highest-risk transactions", "Top 10 by fraud probability")
                        top10 = results.sort_values("Fraud Probability (%)", ascending=False).head(10)
                        show_table(
                            top10[["Row", "Time", "Amount", "Fraud Probability (%)", "Risk tier", "Prediction"]],
                            column_config=RESULT_COLUMNS,
                        )

                    section_heading("Prediction results", "Model output for each uploaded transaction")
                    tier_filter = st.multiselect("Show risk tiers", TIER_ORDER, default=TIER_ORDER)
                    shown = results[results["Risk tier"].isin(tier_filter)]
                    st.caption(f"Showing {len(shown):,} of {total:,} rows")
                    show_table(
                        shown[["Row", "Time", "Amount", "Fraud Probability (%)", "Risk tier", "Prediction"]],
                        column_config=RESULT_COLUMNS,
                    )

                    dl1, dl2, _ = st.columns([1, 1, 2], gap="medium")
                    with dl1:
                        wide(
                            st.download_button,
                            "Download prediction report",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="fraud_predictions.csv",
                            mime="text/csv",
                        )
                    with dl2:
                        wide(
                            st.download_button,
                            "Download fraud alerts only",
                            data=results[results["Prediction"] == "Fraud"].to_csv(index=False).encode("utf-8"),
                            file_name="fraud_alerts.csv",
                            mime="text/csv",
                        )
        except Exception as error:
            st.error(f"The file could not be processed: {error}")
    else:
        md(
            """
            <div class="empty">
                <h3>Upload a CSV to begin</h3>
                <p>Your file is validated first. After scoring you get charts, the riskiest records and downloadable reports.</p>
            </div>
            """
        )

# =========================================================
# 14b. MODEL PERFORMANCE
# =========================================================

elif mode == NAV_PERFORMANCE:
    page_header(
        "Model performance",
        "Held-out test results, baseline comparison, explainability and error analysis.",
        "Model performance",
    )

    if test_df is None:
        md(
            """
            <div class="empty">
                <h3>Test set not found</h3>
                <p>Run <b>python train_model.py</b> once. It creates <b>data/test_set.csv</b> and the report shown on this page.</p>
            </div>
            """
        )
    else:
        y_true, y_prob = test_scores()
        if len(np.unique(y_true)) < 2:
            st.error("The test set needs both fraud and genuine rows to calculate performance.")
            st.stop()

        stats = metrics_at(y_true, y_prob, threshold)
        pr_auc = float(average_precision_score(y_true, y_prob))
        n_test = len(y_true)
        n_fraud = int(y_true.sum())

        k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
        with k1:
            md(kpi_card("PR-AUC", f"{pr_auc:.3f}", "Main metric for rare fraud", TEAL))
        with k2:
            md(kpi_card("Recall", f"{stats['recall'] * 100:.1f}%", f"{stats['tp']} of {n_fraud} frauds caught", GREEN))
        with k3:
            md(kpi_card("Precision", f"{stats['precision'] * 100:.1f}%", f"{stats['fp']} false alarms", AMBER))
        with k4:
            md(kpi_card("F1 score", f"{stats['f1']:.3f}", f"At threshold {threshold:.2f}", INDIGO))
        with k5:
            md(kpi_card("Test set", f"{n_test:,}", f"{n_fraud} fraud ({n_fraud / n_test * 100:.2f}%)", CORAL))

        st.write("")
        tab_results, tab_base, tab_shap, tab_errors, tab_method = st.tabs(
            ["Results", "Baselines", "Explainability", "Error analysis", "Method and limits"]
        )

        with tab_results:
            left, right = st.columns([1.3, 1], gap="large")

            with left:
                with st.container(border=True):
                    section_heading("Precision-recall curve", "The dot is your operating point at the saved threshold")
                    precision_c, recall_c, _ = precision_recall_curve(y_true, y_prob)
                    if len(precision_c) > 2000:
                        keep = np.linspace(0, len(precision_c) - 1, 2000).astype(int)
                        precision_c, recall_c = precision_c[keep], recall_c[keep]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=recall_c, y=precision_c, mode="lines", name="Model",
                                             line=dict(color=TEAL, width=3), fill="tozeroy",
                                             fillcolor="rgba(45,212,191,.10)"))
                    fig.add_trace(go.Scatter(x=[stats["recall"]], y=[stats["precision"]], mode="markers",
                                             name="Saved threshold", marker=dict(color=CORAL, size=13,
                                             line=dict(color="#FFFFFF", width=2))))
                    prevalence = n_fraud / n_test
                    fig.add_hline(y=prevalence, line_dash="dash", line_color="#6F819C",
                                  annotation_text="Random guessing", annotation_position="bottom right")
                    style_fig(fig, 340)
                    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision",
                                      xaxis_range=[0, 1], yaxis_range=[0, 1.02],
                                      legend=dict(orientation="h", y=1.12, x=0))
                    show_plot(fig, "perf_pr")

            with right:
                with st.container(border=True):
                    section_heading("Confusion matrix", "Counts at the saved threshold")
                    counts = np.array([[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]])
                    row_share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
                    labels = [[f"{counts[i][j]:,}<br>{row_share[i][j] * 100:.1f}%" for j in range(2)] for i in range(2)]
                    heat = go.Figure(go.Heatmap(
                        z=row_share, x=["Predicted genuine", "Predicted fraud"],
                        y=["Actual genuine", "Actual fraud"], text=labels, texttemplate="%{text}",
                        colorscale=[[0, "#101B2E"], [1, "#22B7A4"]], showscale=False,
                        hoverinfo="skip", textfont=dict(size=15, color="#EAF0FB"),
                    ))
                    style_fig(heat, 340)
                    heat.update_layout(yaxis=dict(autorange="reversed"))
                    show_plot(heat, "perf_cm")
                    st.caption("Colour shows the share of each actual class; labels show counts.")

            with st.container(border=True):
                section_heading("Score separation", "How well the model separates real fraud from genuine transactions")
                sep = pd.DataFrame({
                    "Fraud probability (%)": y_prob * 100,
                    "Actual": np.where(y_true == 1, "Fraud", "Genuine"),
                })
                sep_fig = px.histogram(sep, x="Fraud probability (%)", color="Actual", nbins=40,
                                       range_x=[0, 100], barmode="overlay", opacity=0.8, log_y=True,
                                       color_discrete_map={"Fraud": CORAL, "Genuine": TEAL})
                style_fig(sep_fig, 280)
                sep_fig.add_vline(x=THRESHOLD_PCT, line_dash="dash", line_color="#FFFFFF", line_width=1.5)
                sep_fig.update_layout(legend_title_text="", yaxis_title="Transactions (log scale)")
                show_plot(sep_fig, "perf_sep")

        with tab_base:
            summary = load_metrics()
            if summary is None:
                st.info("Baseline results are created by train_model.py. Run it once to fill this tab.")
            else:
                section_heading(
                    "Model comparison on the held-out test set",
                    "Each model uses its own threshold, chosen on the validation set (best F1)",
                )
                rows = []
                for name, r in summary["models"].items():
                    rows.append({
                        "Model": name + ("  (used in app)" if name == summary.get("chosen_model") else ""),
                        "PR-AUC": r["pr_auc"], "ROC-AUC": r["roc_auc"], "Precision": r["precision"],
                        "Recall": r["recall"], "F1": r["f1"], "Threshold": r["threshold"],
                    })
                comparison = pd.DataFrame(rows)
                show_table(comparison, column_config={
                    col: st.column_config.NumberColumn(col, format="%.3f")
                    for col in ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Threshold"]
                })
                long = comparison.melt(id_vars="Model", value_vars=["PR-AUC", "Precision", "Recall", "F1"],
                                       var_name="Metric", value_name="Score")
                with st.container(border=True):
                    bars = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                                  color_discrete_sequence=[INDIGO, TEAL, AMBER, CORAL])
                    style_fig(bars, 320)
                    bars.update_layout(legend_title_text="", yaxis_range=[0, 1.02])
                    show_plot(bars, "perf_base")
                st.caption(
                    "Accuracy is deliberately not shown. With rare fraud, a model that flags nothing "
                    "is still about 99.8% accurate."
                )

        with tab_shap:
            section_heading("Global feature importance", "Average absolute SHAP value over a sample of test transactions")
            importance = global_shap().head(15).sort_values()
            with st.container(border=True):
                imp_fig = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h",
                                           marker_color=INDIGO,
                                           hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>"))
                style_fig(imp_fig, 420)
                imp_fig.update_layout(xaxis_title="Mean |SHAP value|", yaxis_title="")
                show_plot(imp_fig, "perf_shap")
            st.caption(
                "The sample holds up to 100 fraud and 200 genuine test rows. Features V1 to V28 are "
                "anonymised, so this shows how the model behaves, not the business reason behind a fraud."
            )

        with tab_errors:
            analysis = test_df[["Time", "Amount"]].copy()
            analysis["Fraud Probability (%)"] = (y_prob * 100).round(2)
            flagged = y_prob >= threshold
            analysis["Outcome"] = np.select(
                [(y_true == 1) & flagged, (y_true == 1) & ~flagged, (y_true == 0) & flagged],
                ["Caught fraud", "Missed fraud", "False alarm"],
                default="Correct genuine",
            )
            e1, e2 = st.columns(2, gap="medium")
            with e1:
                md(kpi_card("Missed frauds", f"{stats['fn']:,}", "Fraud the model let through", CORAL))
            with e2:
                md(kpi_card("False alarms", f"{stats['fp']:,}", "Genuine transactions flagged", AMBER))
            st.write("")

            order = ["Caught fraud", "Missed fraud", "False alarm", "Correct genuine"]
            outcome_table = (
                analysis.groupby("Outcome")
                .agg(Count=("Amount", "size"), **{"Mean amount": ("Amount", "mean"), "Median amount": ("Amount", "median")})
                .rename_axis("Outcome")
                .reindex(order)
                .dropna()
                .reset_index()
            )
            section_heading("Outcome profile", "Compare amounts across outcomes to spot patterns")
            show_table(outcome_table, column_config={
                "Mean amount": st.column_config.NumberColumn(format="%.2f"),
                "Median amount": st.column_config.NumberColumn(format="%.2f"),
            })

            t1, t2 = st.columns(2, gap="large")
            with t1:
                section_heading("Missed frauds", "Lowest scores first: these are the hardest cases")
                missed = analysis[analysis["Outcome"] == "Missed fraud"].sort_values("Fraud Probability (%)").head(10)
                show_table(missed[["Time", "Amount", "Fraud Probability (%)"]], column_config=RESULT_COLUMNS)
            with t2:
                section_heading("False alarms", "Highest scores first")
                alarms = analysis[analysis["Outcome"] == "False alarm"].sort_values("Fraud Probability (%)", ascending=False).head(10)
                show_table(alarms[["Time", "Amount", "Fraud Probability (%)"]], column_config=RESULT_COLUMNS)

        with tab_method:
            summary = load_metrics()
            split = summary["split"] if summary else None
            st.markdown("**How the model was evaluated**")
            if split:
                st.markdown(
                    f"- Stratified split: {split['train']:,} train, {split['validation']:,} validation, "
                    f"{split['test']:,} test rows ({split['fraud_rate_pct']}% fraud overall).\n"
                    f"- Duplicates removed before splitting: {split['duplicates_removed']:,}.\n"
                    "- The threshold was chosen on the validation set. The test set was used once, for reporting."
                )
            else:
                st.markdown("- Run train_model.py to record the split sizes here.")
            st.markdown("**Limits to keep in mind**")
            st.markdown(
                "- The data is a public, anonymised card dataset from 2013 and may not reflect current fraud.\n"
                "- Features V1 to V28 are anonymised, so explanations cannot be tied to business reasons.\n"
                "- Results come from one random split. Rare-class metrics can move noticeably with a different split.\n"
                "- There is no drift monitoring or retraining pipeline, and login uses one shared account."
            )

# =========================================================
# 14c. COST SIMULATOR
# =========================================================

elif mode == NAV_COST:
    page_header(
        "Cost simulator",
        "Find the threshold that costs the least once missed fraud and false alarms are priced.",
        "Cost simulator",
    )

    if test_df is None:
        md(
            """
            <div class="empty">
                <h3>Test set not found</h3>
                <p>Run <b>python train_model.py</b> once. The simulator uses the held-out test set.</p>
            </div>
            """
        )
    else:
        y_true, y_prob = test_scores()
        is_fraud = y_true == 1
        amounts = test_df["Amount"].to_numpy(dtype=float)
        amount_ok = bool((amounts >= 0).all())

        with st.container(border=True):
            section_heading("Assumptions", "Costs are applied to every transaction in the held-out test set")
            c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4], gap="medium")
            with c1:
                modes = ["Fixed cost per missed fraud"] + (["Transaction amount"] if amount_ok else [])
                cost_mode = st.selectbox("Cost of a missed fraud", modes)
            with c2:
                missed_cost = st.number_input("Missed fraud cost", min_value=0.0, value=500.0, step=50.0,
                                              disabled=cost_mode != "Fixed cost per missed fraud")
            with c3:
                alarm_cost = st.number_input("False alarm cost", min_value=0.0, value=10.0, step=5.0)
            with c4:
                start_value = float(min(max(round(threshold, 2), 0.01), 0.99))
                selected_t = st.slider("Threshold to evaluate", 0.01, 0.99, start_value, 0.01)
            if not amount_ok:
                st.caption("Amount looks scaled (it has negative values), so the transaction-amount option is hidden.")

        missed_vec = amounts if cost_mode == "Transaction amount" else np.full(len(y_true), float(missed_cost))

        def cost_at(cutoff):
            return compute_cost_at(y_true, y_prob, cutoff, missed_vec, alarm_cost)

        grid = np.round(np.linspace(0.01, 0.99, 99), 2)
        fn_curve, fp_curve, caught_curve, alarms_curve = cost_curve(y_true, y_prob, grid, missed_vec, alarm_cost)
        total_curve = fn_curve + fp_curve

        best_idx = int(np.argmin(total_curve))
        best_t, best_cost = float(grid[best_idx]), float(total_curve[best_idx])
        selected_cost, selected_fn, selected_fp = cost_at(selected_t)
        saved_cost = cost_at(threshold)[0]
        no_model_cost = float(missed_vec[is_fraud].sum())
        saving = (no_model_cost - selected_cost) / no_model_cost * 100 if no_model_cost > 0 else 0.0

        st.write("")
        q1, q2, q3, q4 = st.columns(4, gap="medium")
        with q1:
            md(kpi_card("Cost at evaluated threshold", f"{selected_cost:,.0f}", f"Threshold {selected_t:.2f}", TEAL))
        with q2:
            md(kpi_card("Cost at saved threshold", f"{saved_cost:,.0f}", f"Threshold {threshold:.2f}", INDIGO))
        with q3:
            md(kpi_card("Cheapest threshold", f"{best_t:.2f}", f"Cost {best_cost:,.0f}", GREEN))
        with q4:
            md(kpi_card("Saving versus no model", f"{saving:.1f}%", f"No model costs {no_model_cost:,.0f}", AMBER))

        if abs(best_t - threshold) >= 0.02:
            st.info(
                f"With these costs the cheapest threshold is {best_t:.2f} (cost {best_cost:,.0f}). "
                f"Your saved threshold {threshold:.2f} costs {saved_cost:,.0f}."
            )
        else:
            st.success("Your saved threshold is close to the cheapest one for these costs.")

        with st.container(border=True):
            section_heading("Threshold comparison", "Exact outcomes on the test set for each threshold")
            compare_rows = []
            for label, cutoff in [
                ("Saved threshold", threshold),
                ("Cheapest threshold", best_t),
                ("Evaluated (slider)", selected_t),
            ]:
                outcome = metrics_at(y_true, y_prob, cutoff)
                compare_rows.append({
                    "Threshold": label,
                    "Value": round(float(cutoff), 3),
                    "Frauds caught": outcome["tp"],
                    "Frauds missed": outcome["fn"],
                    "False alarms": outcome["fp"],
                    "Precision (%)": round(outcome["precision"] * 100, 1),
                    "Recall (%)": round(outcome["recall"] * 100, 1),
                    "Total cost": round(cost_at(cutoff)[0]),
                })
            show_table(pd.DataFrame(compare_rows))

        st.write("")
        left, right = st.columns([1.4, 1], gap="large")

        with left:
            with st.container(border=True):
                section_heading("Total cost by threshold", "Lower is better")
                cost_fig = go.Figure()
                cost_fig.add_trace(go.Scatter(x=grid, y=total_curve, name="Total cost", line=dict(color=TEAL, width=3)))
                cost_fig.add_trace(go.Scatter(x=grid, y=fn_curve, name="Missed fraud cost", line=dict(color=CORAL, width=2, dash="dot")))
                cost_fig.add_trace(go.Scatter(x=grid, y=fp_curve, name="False alarm cost", line=dict(color=AMBER, width=2, dash="dot")))
                cost_fig.add_vline(x=selected_t, line_dash="dash", line_color="#FFFFFF", line_width=1.5)
                cost_fig.add_vline(x=threshold, line_dash="dot", line_color=INDIGO, line_width=2)
                cost_fig.add_vline(x=best_t, line_dash="dot", line_color=GREEN, line_width=2)
                style_fig(cost_fig, 360)
                cost_fig.update_layout(xaxis_title="Threshold", yaxis_title="Cost",
                                       legend=dict(orientation="h", y=1.12, x=0))
                show_plot(cost_fig, "cost_curve")
                st.caption("White: evaluated threshold. Indigo: saved threshold. Green: cheapest threshold.")

        with right:
            with st.container(border=True):
                section_heading("Outcome at evaluated threshold", "Counts on the test set")
                chosen = metrics_at(y_true, y_prob, selected_t)
                md(
                    f"""
                    <div class="stat-row"><span>Frauds caught</span><span>{chosen['tp']:,} of {int(is_fraud.sum()):,}</span></div>
                    <div class="stat-row"><span>Frauds missed</span><span>{chosen['fn']:,}</span></div>
                    <div class="stat-row"><span>False alarms</span><span>{chosen['fp']:,}</span></div>
                    <div class="stat-row"><span>Precision</span><span>{chosen['precision'] * 100:.1f}%</span></div>
                    <div class="stat-row"><span>Recall</span><span>{chosen['recall'] * 100:.1f}%</span></div>
                    <div class="stat-row"><span>Missed fraud cost</span><span>{selected_fn:,.0f}</span></div>
                    <div class="stat-row"><span>False alarm cost</span><span>{selected_fp:,.0f}</span></div>
                    """
                )

        with st.container(border=True):
            section_heading("Catch rate versus false alarms", "Raising the threshold means fewer alarms but more missed fraud")
            trade = make_subplots(specs=[[{"secondary_y": True}]])
            trade.add_trace(go.Scatter(x=grid, y=caught_curve, name="Frauds caught (%)", line=dict(color=GREEN, width=3)), secondary_y=False)
            trade.add_trace(go.Scatter(x=grid, y=alarms_curve, name="False alarms", line=dict(color=AMBER, width=3)), secondary_y=True)
            trade.add_vline(x=selected_t, line_dash="dash", line_color="#FFFFFF", line_width=1.5)
            style_fig(trade, 300)
            trade.update_layout(xaxis_title="Threshold", legend=dict(orientation="h", y=1.15, x=0))
            trade.update_yaxes(title_text="Frauds caught (%)", secondary_y=False, range=[0, 102])
            trade.update_yaxes(title_text="False alarms", secondary_y=True, showgrid=False)
            show_plot(trade, "cost_trade")

# =========================================================
# 15. AUDIT HISTORY
# =========================================================

elif mode == NAV_HISTORY:
    page_header(
        "Prediction history",
        "Search, filter and export every saved prediction.",
        "Audit history",
    )

    history = get_history()

    if history.empty:
        md(
            """
            <div class="empty">
                <h3>No prediction history yet</h3>
                <p>Predictions are saved automatically when you analyze a transaction or a file.</p>
            </div>
            """
        )
    else:
        history = add_tiers(history, "fraud_probability")
        total = len(history)
        fraud_total = int((history["prediction"] == "FRAUD").sum())
        genuine_total = int((history["prediction"] == "GENUINE").sum())

        h1, h2, h3, h4 = st.columns(4, gap="medium")
        with h1:
            md(kpi_card("Total analyzed", f"{total:,}", "All saved records", TEAL))
        with h2:
            md(kpi_card("Fraud alerts", f"{fraud_total:,}", f"{fraud_total / total * 100:.2f}% of records", CORAL))
        with h3:
            md(kpi_card("Genuine", f"{genuine_total:,}", "Cleared by the model", GREEN))
        with h4:
            md(kpi_card("Average risk score", f"{history['fraud_probability'].mean():.1f}%", "Mean fraud probability", INDIGO))

        st.write("")
        section_heading("Transaction records", "Filter and inspect saved predictions")

        f1, f2, f3, f4 = st.columns([1.6, 1, 1, 1.4], gap="medium")
        with f1:
            search_text = st.text_input("Search", placeholder="Transaction ID or decision")
        with f2:
            decision_filter = st.selectbox("Decision", ["All", "FRAUD", "GENUINE"])
        with f3:
            tier_filter = st.selectbox("Risk tier", ["All"] + TIER_ORDER)
        with f4:
            valid_dates = history["analyzed_at"].dropna()
            date_range = None
            if not valid_dates.empty:
                min_date, max_date = valid_dates.min().date(), valid_dates.max().date()
                date_range = st.date_input(
                    "Analyzed between",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )

        filtered = history.copy()
        if decision_filter != "All":
            filtered = filtered[filtered["prediction"] == decision_filter]
        if tier_filter != "All":
            filtered = filtered[filtered["Risk tier"] == tier_filter]
        if search_text.strip():
            term = search_text.strip().upper()
            filtered = filtered[
                filtered["id"].astype(str).str.contains(term, na=False, regex=False)
                | filtered["prediction"].str.contains(term, na=False, regex=False)
            ]
        if date_range is not None and isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start, end = date_range
            in_range = filtered["analyzed_at"].dt.date.between(start, end)
            filtered = filtered[in_range | filtered["analyzed_at"].isna()]

        display = filtered.rename(
            columns={
                "id": "Transaction ID",
                "transaction_amount": "Amount",
                "fraud_probability": "Fraud Probability (%)",
                "prediction": "Decision",
                "analyzed_at": "Analyzed at",
                "analyst": "Analyst",
            }
        )
        display["Analyst"] = display["Analyst"].fillna("n/a")

        st.caption(f"Showing {len(filtered):,} of {total:,} records")
        show_table(
            display[["Transaction ID", "Amount", "Fraud Probability (%)", "Risk tier", "Decision", "Analyst", "Analyzed at"]],
            column_config={
                **RESULT_COLUMNS,
                "Analyzed at": st.column_config.DatetimeColumn("Analyzed at", format="YYYY-MM-DD HH:mm:ss"),
            },
        )

        wide(
            st.download_button,
            "Download filtered history",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        with st.expander("Maintenance"):
            if st.session_state.get("role") != "admin":
                st.caption("Only admin accounts can delete saved history.")
            else:
                st.caption("Remove all saved predictions, for example to clear demo runs before a presentation.")
                confirm = st.checkbox("I understand this permanently deletes all saved predictions")
                if st.button("Delete all history", disabled=not confirm):
                    with sqlite3.connect(DATABASE_PATH) as conn:
                        conn.execute("DELETE FROM predictions")
                    st.rerun()

# =========================================================
# 16. FOOTER
# =========================================================

md(
    """
    <div style="border-top:1px solid rgba(148,163,184,.13);margin-top:35px;padding-top:15px;
                display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <span style="color:#71829B;font-size:11px;">Fraud Intelligence · Transaction risk monitoring</span>
        <span style="color:#71829B;font-size:11px;">Machine learning decision support · Academic demonstration</span>
    </div>
    """
)