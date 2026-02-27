import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.path.join("models", "best_model.joblib")

app = FastAPI(title="Churn Prediction API", version="1.0")

model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

class PredictRequest(BaseModel):
    features: dict

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(req: PredictRequest):
    global model
    if model is None:
        raise RuntimeError("Model not found. Train first to create models/best_model.joblib")

    import pandas as pd
    X = pd.DataFrame([req.features])

    prob = float(model.predict_proba(X)[:, 1][0])
    pred = "Yes" if prob >= 0.5 else "No"

    return {"churn_probability": round(prob, 2), "prediction": pred}