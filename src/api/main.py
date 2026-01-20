from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from src.api.schema import FEATURE_COLUMNS
from src.api.request_schema import ReadmissionRequest
app = FastAPI(title="Hospital Readmission Predictor")

model = joblib.load("models/readmission_model.pkl")

@app.post("/predict")
def predict(request: ReadmissionRequest):
    try:
        df = pd.DataFrame([request.dict()])
        df = df[FEATURE_COLUMNS]

        # Prediction
        prob = model.predict_proba(df)[0][1]

        return {
            "readmission_probability": round(float(prob), 3)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
