from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator
from typing import List
import joblib
import numpy as np
import os

app = FastAPI(title="AI Cloud Security API", version="1.0")

# load models at startup
MODEL_PATHS = {
    "random_forest": "models_saved/random_forest.pkl",
    "xgboost":       "models_saved/xgboost.pkl",
    "mlp":           "models_saved/mlp.pkl",
    "isolation":     "models_saved/isolation.pkl",
}

LOADED_MODELS: dict = {}

for _name, _path in MODEL_PATHS.items():
    if os.path.exists(_path):
        try:
            LOADED_MODELS[_name] = joblib.load(_path)
            print(f"loaded: {_name}")
        except Exception as e:
            print(f"failed to load {_name}: {e}")
    else:
        print(f"not found, skipping: {_path}")

EXPECTED_FEATURES = 78


class PredictionRequest(BaseModel):
    features: List[float]
    model: str = "random_forest"


    @field_validator('features')
    @classmethod
    def check_feature_length(cls, v):
        if len(v) != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features, got {len(v)}."
            )
        return v


class PredictionResponse(BaseModel):
    prediction: int
    score: float
    risk_level: str
    model_used: str


@app.get("/health")
def health():
    return {
        "status":           "ok",
        "models_available": list(LOADED_MODELS.keys()),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest):

    if data.model not in LOADED_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{data.model}' not available. "
                   f"Available: {list(LOADED_MODELS.keys())}",
        )

    model    = LOADED_MODELS[data.model]
    features = np.array(data.features, dtype=float).reshape(1, -1)

    try:
        prediction = int(model.predict(features)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    if hasattr(model, "predict_proba"):
        score = float(model.predict_proba(features)[0][1])
    elif hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(features)[0])
        score     = float(1 / (1 + np.exp(raw_score)))
    else:
        score = float(prediction)

    # simple risk buckets
    if score > 0.9:
        risk = "CRITICAL"
    elif score > 0.7:
        risk = "HIGH"
    elif score > 0.4:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return PredictionResponse(
        prediction=prediction,
        score=score,
        risk_level=risk,
        model_used=data.model,
    )