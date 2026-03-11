"""
Backend module: Authentication + ML model loading & drift prediction.
Uses MongoDB for user storage when available; falls back to in-memory.
"""
import hashlib
import os
import joblib
import numpy as np
import pandas as pd

# --- Authentication ---
DEFAULT_USERS = [
    {"username": "admin", "email": "admin@example.com", "name": "Admin", "password": "admin123"},
    {"username": "user", "email": "user@example.com", "name": "User", "password": "user123"},
    {"username": "niveda01", "email": "niveda01@example.com", "name": "Niveda", "password": "niveda01"},
]


def _hash(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def _use_mongo() -> bool:
    """True if MongoDB is available and should be used."""
    try:
        from db import is_connected
        return is_connected()
    except Exception:
        return False


def _mongo_users():
    from db import users_collection, ensure_indexes
    ensure_indexes()
    return users_collection()


def _seed_mongo_users():
    """Seed default users into MongoDB if collection is empty."""
    try:
        col = _mongo_users()
        if col.count_documents({}) > 0:
            return
        for u in DEFAULT_USERS:
            doc = {
                "username": u["username"],
                "email": u["email"].lower(),
                "name": u["name"],
                "password": _hash(u["password"]),
            }
            try:
                col.insert_one(doc)
            except Exception:
                pass
    except Exception:
        pass


def init_users(session_state):
    """Initialize auth: use MongoDB if available, else in-memory. Seed defaults when using MongoDB."""
    if _use_mongo():
        _seed_mongo_users()
        session_state["auth_backend"] = "mongo"
        return
    # In-memory fallback
    session_state["auth_backend"] = "memory"
    if "users_db" not in session_state:
        session_state["users_db"] = {
            u["username"]: {"password": _hash(u["password"]), "email": u["email"], "name": u["name"]}
            for u in DEFAULT_USERS
        }
    if "email_lookup" not in session_state:
        session_state["email_lookup"] = {}
        for uname, data in session_state["users_db"].items():
            if isinstance(data, dict) and "email" in data:
                session_state["email_lookup"][data["email"]] = uname
            session_state["email_lookup"][uname] = uname


def _normalize_login(val):
    if not val:
        return ""
    return str(val).strip().lower()


def verify_user(session_state, username_or_email: str, password: str):
    """
    Verify credentials. Returns (success: bool, username: str|None, error: str|None).
    """
    uname = _normalize_login(username_or_email)
    pw = password
    if not uname or not pw:
        return False, None, "Please enter both username/email and password."

    if _use_mongo():
        try:
            col = _mongo_users()
            user = col.find_one({"$or": [{"username": uname}, {"email": uname}]})
            if not user:
                user = col.find_one({"username": {"$regex": f"^{uname}$", "$options": "i"}})
            if not user:
                return False, None, "User not found. Sign up first or use: admin / admin123"
            if _hash(pw) != user.get("password"):
                return False, None, "Invalid password."
            return True, user["username"], None
        except Exception as e:
            return False, None, f"Database error: {str(e)[:80]}"

    # In-memory
    login_key = None
    lookup = session_state.get("email_lookup", {})
    udb = session_state.get("users_db", {})
    if "@" in uname:
        login_key = lookup.get(uname)
    else:
        login_key = uname if uname in udb else None
        if not login_key:
            for k in udb:
                if k.lower() == uname:
                    login_key = k
                    break
    if not login_key or login_key not in udb:
        return False, None, "User not found. Sign up first or use: admin / admin123"
    ud = udb[login_key]
    stored = ud.get("password", ud) if isinstance(ud, dict) else ud
    if _hash(pw) != stored:
        return False, None, "Invalid password."
    return True, login_key, None


def register_user(session_state, name: str, email: str, password: str, terms_ok: bool):
    """
    Register new user. Returns (success: bool, error: str|None).
    """
    email = str(email).strip().lower()
    name = str(name).strip()
    if not name or not email or not password:
        return False, "Please fill all required fields."
    if not terms_ok:
        return False, "Please accept Terms & Conditions."

    if _use_mongo():
        try:
            col = _mongo_users()
            if col.find_one({"email": email}):
                return False, "Email already registered. Sign in instead."
            base = email.split("@")[0] if "@" in email else name.lower().replace(" ", "_")
            username = base
            c = 1
            while col.find_one({"username": username}):
                username = f"{base}{c}"
                c += 1
            col.insert_one({
                "username": username,
                "email": email,
                "name": name,
                "password": _hash(password),
            })
            return True, None
        except Exception as e:
            return False, f"Database error: {str(e)[:80]}"

    # In-memory
    lookup = session_state.get("email_lookup", {})
    udb = session_state.get("users_db", {})
    if email in lookup:
        return False, "Email already registered. Sign in instead."
    base = email.split("@")[0] if "@" in email else name.lower().replace(" ", "_")
    username = base
    c = 1
    while username in udb:
        username = f"{base}{c}"
        c += 1
    udb[username] = {"password": _hash(password), "email": email, "name": name}
    lookup[email] = username
    lookup[username] = username
    return True, None


# --- ML Model & Drift Prediction ---
def load_ml_model():
    """
    Load Isolation Forest model, scaler, label encoder.
    Returns (model, scaler, label_encoder, error_msg).
    On success, error_msg is None or an info string (e.g. retrained).
    """
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    def _recreate_from_csv():
        df = pd.read_csv("preprocessed_sensor_data.csv")
        cols = [
            "sensor_id", "temperature_C", "temp_ma_5", "temp_ma_15",
            "temp_std_5", "temp_delta", "hour_of_day", "is_daytime", "seasonal_trend",
        ]
        X = df[[c for c in cols if c in df.columns]].copy()
        if "sensor_id" not in X.columns:
            X["sensor_id"] = 0.0
        X = X[cols]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=42, max_samples="auto"
        )
        model.fit(X_scaled)
        le = LabelEncoder()
        le.fit(X["sensor_id"].astype(str).unique())
        try:
            joblib.dump(model, "isolation_forest_model.pkl")
            joblib.dump(scaler, "scaler.pkl")
            joblib.dump(le, "label_encoder.pkl")
        except Exception:
            pass
        return model, scaler, le

    def _fallback():
        rng = np.random.RandomState(42)
        X = rng.randn(100, 9)
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        model = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=42, max_samples="auto"
        )
        model.fit(X)
        le = LabelEncoder()
        le.fit(["0", "TS_001"])
        return model, scaler, le

    try:
        if all(
            os.path.exists(p)
            for p in ("isolation_forest_model.pkl", "scaler.pkl", "label_encoder.pkl")
        ):
            try:
                model = joblib.load("isolation_forest_model.pkl")
                scaler = joblib.load("scaler.pkl")
                le = joblib.load("label_encoder.pkl")
                return model, scaler, le, None
            except Exception as e:
                msg = str(e).lower()
                if any(x in msg for x in ("dtype", "incompatible", "missing_go_to_left", "node array")):
                    if os.path.exists("preprocessed_sensor_data.csv"):
                        m, s, l = _recreate_from_csv()
                        return m, s, l, "Model retrained (version mismatch fixed)."
                    m, s, l = _fallback()
                    return m, s, l, "Using fallback model; add preprocessed_sensor_data.csv to retrain."
                raise
        if os.path.exists("preprocessed_sensor_data.csv"):
            m, s, l = _recreate_from_csv()
            return m, s, l, "Model trained from preprocessed_sensor_data.csv."
        m, s, l = _fallback()
        return m, s, l, "Using fallback model."
    except Exception as e:
        try:
            m, s, l = _fallback()
            return m, s, l, f"Load failed; using fallback. ({str(e)[:60]})"
        except Exception as e2:
            return None, None, None, str(e2)[:200]


def calculate_features(user_input):
    """Build feature dict for ML from user input."""
    from datetime import datetime
    t = user_input["temperature_C"]
    r = user_input.get("reference_temp", t)
    h = datetime.now().hour
    m = datetime.now().month
    return {
        "temperature_C": t,
        "temp_ma_5": t,
        "temp_ma_15": t,
        "temp_std_5": abs(t - r) * 0.5,
        "temp_delta": t - r,
        "hour_of_day": (h - 12) / 12,
        "is_daytime": 1 if 6 <= h <= 18 else -1,
        "seasonal_trend": np.sin(2 * np.pi * m / 12),
    }


def predict_drift(user_input, model, scaler, label_encoder):
    """
    Run drift prediction. Returns dict with drift_detected, anomaly_score, actual_drift,
    measured_temp, reference_temp, or None on error.
    """
    try:
        sid = user_input.get("sensor_id", "TS_001")
        feats = calculate_features(user_input)
        try:
            enc = label_encoder.transform([str(sid)])[0]
        except Exception:
            enc = 0
        cols = [
            "sensor_id", "temperature_C", "temp_ma_5", "temp_ma_15",
            "temp_std_5", "temp_delta", "hour_of_day", "is_daytime", "seasonal_trend",
        ]
        row = [[
            enc, feats["temperature_C"], feats["temp_ma_5"], feats["temp_ma_15"],
            feats["temp_std_5"], feats["temp_delta"], feats["hour_of_day"],
            feats["is_daytime"], feats["seasonal_trend"],
        ]]
        X = pd.DataFrame(row, columns=cols)
        Xs = scaler.transform(X)
        pred = model.predict(Xs)[0]
        score = model.decision_function(Xs)[0]
        measured = user_input["temperature_C"]
        ref = user_input.get("reference_temp", measured)
        drift = measured - ref
        return {
            "drift_detected": 1 if pred == -1 else 0,
            "anomaly_score": float(score),
            "actual_drift": drift,
            "measured_temp": measured,
            "reference_temp": ref,
        }
    except Exception:
        return None


def get_drift_status(actual_drift, anomaly_score):
    """Return (status_emoji, status_class, recommendation)."""
    a = abs(actual_drift)
    if a <= 0.2:
        return "🟢 Normal", "healthy", "No action needed"
    if a <= 0.5:
        return "🟡 Warning", "warning", "Monitor closely"
    return "🔴 Critical", "critical", "Immediate recalibration required"
