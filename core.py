"""
core.py - pure helper functions used by app.py, train.py and the tests.

Nothing in here imports Streamlit, so every function can be unit tested.
"""

import hashlib
import hmac
import secrets as _secrets

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

PBKDF2_ITERATIONS = 200_000


# ---------------------------------------------------------------- passwords


def hash_password(password, salt=None, iterations=PBKDF2_ITERATIONS):
    """Return 'pbkdf2_sha256$iterations$salt$hash' for storing in secrets."""
    salt = salt if salt is not None else _secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        scheme, iterations, salt_hex, hash_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, AttributeError):
        return False


def users_from_secrets(secrets):
    """
    Build {username: {"password_hash" or "password": ..., "role": ...}} from a secrets mapping.

    Supports the new [users.<name>] tables and the old single [auth] section
    (the old account becomes an admin).
    """
    users = {}
    section = secrets.get("users") or {}
    for name in section:
        users[str(name)] = dict(section[name])
    legacy = secrets.get("auth")
    if legacy and "username" in legacy and "password" in legacy:
        users.setdefault(
            str(legacy["username"]), {"password": str(legacy["password"]), "role": "admin"}
        )
    return users


def authenticate(username, password, users):
    """Return the user's role if the credentials are valid, otherwise None."""
    record = users.get(username)
    if record is None:
        # Do comparable work for unknown users so timing does not reveal valid names.
        hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"\0" * 16, 20_000)
        return None
    stored_hash = record.get("password_hash")
    if stored_hash:
        valid = verify_password(password, stored_hash)
    else:
        plain = record.get("password")
        valid = plain is not None and hmac.compare_digest(
            password.encode("utf-8"), str(plain).encode("utf-8")
        )
    return record.get("role", "analyst") if valid else None


# ---------------------------------------------------------------- risk logic


def risk_tier(probability_pct, threshold_pct):
    """Low below half the threshold, Review up to the threshold, High at or above it."""
    if probability_pct >= threshold_pct:
        return "High"
    if probability_pct >= threshold_pct * 0.5:
        return "Review"
    return "Low"


def tier_labels(values, threshold_pct):
    values = np.asarray(values, dtype=float)
    return np.select(
        [values >= threshold_pct, values >= threshold_pct * 0.5],
        ["High", "Review"],
        default="Low",
    )


def best_f1_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def metrics_at(y_true, y_prob, cutoff):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    predicted = y_prob >= cutoff
    actual = y_true == 1
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    tn = int((~predicted & ~actual).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------- costs


def cost_at(y_true, y_prob, cutoff, missed_cost, alarm_cost):
    """Return (total, missed-fraud cost, false-alarm cost). missed_cost may be a number or per-row array."""
    y_true = np.asarray(y_true)
    is_fraud = y_true == 1
    flagged = np.asarray(y_prob) >= cutoff
    missed = np.broadcast_to(np.asarray(missed_cost, dtype=float), y_true.shape)
    fn_cost = float(missed[(~flagged) & is_fraud].sum())
    fp_cost = float((flagged & ~is_fraud).sum() * alarm_cost)
    return fn_cost + fp_cost, fn_cost, fp_cost


def cost_curve(y_true, y_prob, grid, missed_cost, alarm_cost):
    """Return (missed cost, false-alarm cost, % frauds caught, false-alarm count) for each threshold in grid."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    is_fraud = y_true == 1
    missed = np.broadcast_to(np.asarray(missed_cost, dtype=float), y_true.shape)
    flagged = y_prob[None, :] >= np.asarray(grid)[:, None]
    fn_cost = ((~flagged) & is_fraud[None, :]) @ missed
    alarms = (flagged & ~is_fraud[None, :]).sum(axis=1)
    fp_cost = alarms * float(alarm_cost)
    caught = (flagged & is_fraud[None, :]).sum(axis=1) / max(int(is_fraud.sum()), 1) * 100
    return fn_cost, fp_cost, caught, alarms


# ---------------------------------------------------------------- batch validation


def validate_batch(frame, feature_names):
    """Return (numeric feature frame, []) when valid, or (None, [error messages])."""
    frame = frame.drop(columns=["Class"], errors="ignore")
    missing = [col for col in feature_names if col not in frame.columns]
    if missing:
        return None, ["Missing required columns: " + ", ".join(missing)]
    if frame.empty:
        return None, ["The uploaded CSV contains no transactions."]
    numeric = frame[feature_names].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    bad = numeric.isna().sum()
    bad = bad[bad > 0]
    if not bad.empty:
        detail = ", ".join(f"{col} ({int(n)})" for col, n in bad.head(8).items())
        more = " and more" if len(bad) > 8 else ""
        return None, [f"The CSV contains missing, non-numeric or infinite values in: {detail}{more}."]
    return numeric, []


# ---------------------------------------------------------------- reference data


def make_reference(frame, label="Class"):
    """Small summary of the training data so the app does not need the full CSV."""
    features = [col for col in frame.columns if col != label]
    quantiles = []
    if "Amount" in frame.columns:
        quantiles = [float(v) for v in np.quantile(frame["Amount"], np.linspace(0, 1, 101))]
    return {
        "features": features,
        "n_rows": int(len(frame)),
        "fraud_rate_pct": float(frame[label].mean() * 100) if label in frame.columns else 0.0,
        "amount_quantiles": quantiles,
        "feature_mean": {col: float(frame[col].mean()) for col in features},
        "feature_std": {col: float(frame[col].std()) for col in features},
    }


def amount_percentile(reference, amount):
    quantiles = reference.get("amount_quantiles")
    if not quantiles:
        return 0.0
    return float(np.interp(amount, quantiles, np.linspace(0, 100, len(quantiles))))


def feature_shift(frame, reference):
    """Absolute shift of each feature's mean from the reference mean, in reference standard deviations."""
    mean = pd.Series(reference["feature_mean"])
    std = pd.Series(reference["feature_std"]).replace(0, np.nan)
    shift = ((frame[mean.index].mean() - mean) / std).abs().dropna()
    return shift.sort_values(ascending=False)