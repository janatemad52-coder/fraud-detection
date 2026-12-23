import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from features import add_features  # لازم يتستورد عشان joblib يلاقي الدالة

bundle = joblib.load("fraud_xgb_pipeline.joblib")
model = bundle["model"]
THRESHOLD = bundle["threshold"]

# نفس ترتيب الأعمدة اللي اتدرب عليه الموديل
FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

app = FastAPI(title="Fraud Detection API")

@app.get("/")
def home():
    return {"status": "ok", "message": "Fraud detection API is running"}

@app.post("/predict")
def predict(transaction: dict[str, float]):
    missing = [c for c in FEATURE_COLS if c not in transaction]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing fields: {missing}")

    row = pd.DataFrame([{c: transaction[c] for c in FEATURE_COLS}])
    proba = float(model.predict_proba(row)[0, 1])

    return {
        "fraud_probability": round(proba, 6),
        "threshold": THRESHOLD,
        "is_fraud": proba >= THRESHOLD,
    }