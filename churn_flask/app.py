"""
Purwarupa Deployment Flask - Prediksi Customer Churn (Telco)
Kelompok 1 - Machine Learning (SI-5203), Universitas Tanjungpura

Menjalankan model XGBoost + preprocessor hasil notebook
(churn_xgboost_artifacts.pkl) sebagai web app dan REST API.
"""
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, render_template, request

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "MODEL_PATH", os.path.join(BASE_DIR, "churn_xgboost_artifacts.pkl")
)
# Notebook (7.3) menyarankan threshold 0.40-0.45 bila anggaran promo cukup.
THRESHOLD = float(os.environ.get("CHURN_THRESHOLD", 0.50))

app = Flask(__name__)

# ------------------------------------------------------------------
# MUAT ARTEFAK (sekali saat server start)
# ------------------------------------------------------------------
JSON_PATH = os.path.join(BASE_DIR, "churn_xgb_model.json")
PRE_PATH = os.path.join(BASE_DIR, "churn_preprocessor.pkl")

if os.path.exists(JSON_PATH) and os.path.exists(PRE_PATH):
    # Cara disarankan: model XGBoost format JSON (aman lintas versi) + preprocessor
    from xgboost import XGBClassifier
    preprocessor = joblib.load(PRE_PATH)["preprocessor"]
    model = XGBClassifier()
    model.load_model(JSON_PATH)
    print("Model dimuat dari churn_xgb_model.json")
else:
    # Cadangan: satu file pickle berisi semuanya
    artifacts = joblib.load(MODEL_PATH)
    model = artifacts["model"]
    preprocessor = artifacts["preprocessor"]
    print("Model dimuat dari churn_xgboost_artifacts.pkl")
INPUT_COLUMNS = list(preprocessor.feature_names_in_)  # kolom setelah add_features

# ------------------------------------------------------------------
# SKEMA INPUT (kategori valid sesuai dataset Telco)
# ------------------------------------------------------------------
YES_NO = ["Yes", "No"]
ADDON = ["Yes", "No", "No internet service"]
CATEGORICAL = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ADDON,
    "OnlineBackup": ADDON,
    "DeviceProtection": ADDON,
    "TechSupport": ADDON,
    "StreamingTV": ADDON,
    "StreamingMovies": ADDON,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
INTERNET_ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


# ------------------------------------------------------------------
# REKAYASA FITUR - SALINAN PERSIS dari notebook (Tahap 4.4)
# ------------------------------------------------------------------
def add_features(data):
    """Bentuk fitur per pelanggan menggunakan aturan tetap, tanpa target."""
    result = data.copy()

    result["TotalChargesMissing"] = result["TotalCharges"].isna().astype("int64")
    result["IsNewCustomer"] = (
        result["tenure"].le(12).astype(float)
        .where(result["tenure"].notna(), np.nan)
    )

    auto_methods = ["Bank transfer (automatic)", "Credit card (automatic)"]
    result["HasAutoPayment"] = (
        result["PaymentMethod"].isin(auto_methods).astype(float)
        .where(result["PaymentMethod"].notna(), np.nan)
    )

    service_flags = pd.DataFrame(index=result.index)
    service_flags["PhoneService"] = result["PhoneService"].map({"Yes": 1, "No": 0})
    service_flags["InternetService"] = result["InternetService"].map(
        {"DSL": 1, "Fiber optic": 1, "No": 0}
    )
    for col in INTERNET_ADDONS:
        service_flags[col] = result[col].map(
            {"Yes": 1, "No": 0, "No internet service": 0}
        )
    result["NumServices"] = service_flags.sum(axis=1, min_count=8)
    return result


# ------------------------------------------------------------------
# VALIDASI & PEMBENTUKAN DATAFRAME
# ------------------------------------------------------------------
class ValidationError(Exception):
    pass


def _to_number(payload, key, lo, hi, required=True, integer=False):
    raw = payload.get(key)
    if raw is None or str(raw).strip() == "":
        if required:
            raise ValidationError(f"Field '{key}' wajib diisi.")
        return np.nan  # TotalCharges kosong -> diimputasi preprocessor
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise ValidationError(f"Field '{key}' harus berupa angka.")
    if not np.isfinite(value) or value < lo or value > hi:
        raise ValidationError(f"Field '{key}' harus di antara {lo} dan {hi}.")
    return int(value) if integer else value


def build_row(payload):
    """Validasi payload dan kembalikan satu baris data mentah (dict)."""
    row = {}
    for col, options in CATEGORICAL.items():
        value = str(payload.get(col, "")).strip()
        if value not in options:
            raise ValidationError(
                f"Field '{col}' tidak valid. Pilihan: {', '.join(options)}."
            )
        row[col] = value

    senior = _to_number(payload, "SeniorCitizen", 0, 1, integer=True)
    row["SeniorCitizen"] = senior
    row["tenure"] = _to_number(payload, "tenure", 0, 120, integer=True)
    row["MonthlyCharges"] = _to_number(payload, "MonthlyCharges", 0, 500)
    row["TotalCharges"] = _to_number(payload, "TotalCharges", 0, 100000, required=False)

    # Konsistensi logika bisnis (sama seperti struktur dataset asli)
    if row["PhoneService"] == "No":
        row["MultipleLines"] = "No phone service"
    if row["InternetService"] == "No":
        for col in INTERNET_ADDONS:
            row[col] = "No internet service"
    return row


def to_model_input(row):
    df = add_features(pd.DataFrame([row]))
    return df[INPUT_COLUMNS]  # urutan kolom sama dengan saat training


# ------------------------------------------------------------------
# INTERPRETASI BISNIS
# ------------------------------------------------------------------
def risk_level(prob):
    if prob >= 0.70:
        return "Tinggi"
    if prob >= 0.40:
        return "Sedang"
    return "Rendah"


def retention_recommendations(row, feats):
    """Aturan rekomendasi retensi berdasarkan Bab 7.2 notebook."""
    recs = []
    if row["Contract"] == "Month-to-month":
        recs.append("Tawarkan diskon 10-15% atau gratis biaya bulan pertama "
                    "untuk beralih ke kontrak 1 atau 2 tahun.")
    if feats["IsNewCustomer"] == 1:
        recs.append("Pelanggan baru (<= 12 bulan): jadwalkan proactive check-in "
                    "bulan ke-3 dan ke-6 serta berikan poin loyalitas bertahap.")
    if (row["InternetService"] == "Fiber optic"
            and row["MonthlyCharges"] > 70 and feats["NumServices"] <= 4):
        recs.append("Pengguna Fiber optic bertagihan tinggi dengan sedikit layanan: "
                    "audit kualitas jaringan dan beri bundling gratis "
                    "OnlineSecurity + TechSupport selama 3 bulan.")
    if row["PaymentMethod"] == "Electronic check":
        recs.append("Beri cashback/bonus kuota agar pindah ke autodebet "
                    "(kartu kredit atau transfer bank otomatis).")
    if not recs:
        recs.append("Tidak ada pemicu risiko utama dari aturan bisnis; "
                    "cukup pantau dan pertahankan kualitas layanan.")
    return recs


def top_drivers(x_prepared, n=5):
    """Kontribusi fitur terhadap prediksi (XGBoost pred_contribs, mirip SHAP)."""
    try:
        booster = model.get_booster()
        dmat = xgb.DMatrix(x_prepared, feature_names=list(x_prepared.columns))
        contribs = booster.predict(dmat, pred_contribs=True)[0][:-1]  # buang bias
        order = np.argsort(-np.abs(contribs))[:n]
        return [
            {
                "feature": x_prepared.columns[i],
                "effect": "meningkatkan risiko" if contribs[i] > 0 else "menurunkan risiko",
                "contribution": round(float(contribs[i]), 3),
            }
            for i in order if abs(contribs[i]) > 1e-6
        ]
    except Exception:  # penjelasan bersifat tambahan, jangan gagalkan prediksi
        return []


def predict_one(payload):
    row = build_row(payload)
    x_raw = to_model_input(row)
    x_arr = preprocessor.transform(x_raw)
    x_prep = pd.DataFrame(x_arr, columns=preprocessor.get_feature_names_out())

    prob = float(model.predict_proba(x_prep)[0, 1])
    feats = x_raw.iloc[0]
    return {
        "churn_probability": round(prob, 4),
        "prediction": "Churn" if prob >= THRESHOLD else "Tidak Churn",
        "risk_level": risk_level(prob),
        "threshold": THRESHOLD,
        "engineered_features": {
            "IsNewCustomer": int(feats["IsNewCustomer"]),
            "HasAutoPayment": int(feats["HasAutoPayment"]),
            "NumServices": int(feats["NumServices"]),
            "TotalChargesMissing": int(feats["TotalChargesMissing"]),
        },
        "top_drivers": top_drivers(x_prep),
        "recommendations": retention_recommendations(row, feats),
    }


# ------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", options=CATEGORICAL, threshold=THRESHOLD)


@app.route("/health")
def health():
    return jsonify(status="ok", model=type(model).__name__,
                   n_input_columns=len(INPUT_COLUMNS), threshold=THRESHOLD)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Body harus berupa JSON object."), 400
    try:
        return jsonify(predict_one(payload))
    except ValidationError as e:
        return jsonify(error=str(e)), 400


@app.route("/api/predict_batch", methods=["POST"])
def api_predict_batch():
    payload = request.get_json(silent=True)
    if not isinstance(payload, list) or not payload:
        return jsonify(error="Body harus berupa JSON array berisi pelanggan."), 400
    if len(payload) > 1000:
        return jsonify(error="Maksimal 1000 pelanggan per permintaan."), 400
    results = []
    for i, item in enumerate(payload):
        try:
            results.append({"index": i, **predict_one(item)})
        except ValidationError as e:
            return jsonify(error=f"Data ke-{i}: {e}"), 400
    return jsonify(results=results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)