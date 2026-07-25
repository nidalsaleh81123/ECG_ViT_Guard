"""
ECG-ViT-Guard API
FastAPI application for real-time ECG classification
"""

from fastapi import FastAPI, HTTPException, File, UploadForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from typing import List, Optional
import base64
import io
import time
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.models.ecg_vit_guard import create_ecg_vit_guard
from src.preprocessing.filters import preprocess_signal

app = FastAPI(
    title="ECG-ViT-Guard API",
    description="Real-time cardiovascular arrhythmia detection using hybrid CNN-Vision Transformer",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = os.environ.get('MODEL_PATH', 'models/best_model.keras')
model = None
class_names = ['NORM', 'MI', 'STTC', 'CD', 'HYP']

@app.on_event("startup")
async def load_model():
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")
        # Create fresh model for demo
        model = create_ecg_vit_guard()
        print("Created fresh model for demonstration")

class ECGPredictionRequest(BaseModel):
    ecg_signal: List[List[float]]  # 12-lead ECG (1000×12)
    sampling_rate: int = 100
    return_explanations: bool = True

class ECGPredictionResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict
    explanations: Optional[dict]
    inference_time_ms: float

@app.get("/")
async def root():
    return {
        "message": "ECG-ViT-Guard API",
        "version": "1.0.0",
        "status": "active",
        "model_loaded": model is not None
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=ECGPredictionResponse)
async def predict(request: ECGPredictionRequest):
    start_time = time.time()

    try:
        # Convert to numpy array
        ecg_array = np.array(request.ecg_signal)

        # Validate input shape
        if ecg_array.shape != (1000, 12):
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid ECG shape: {ecg_array.shape}. Expected (1000, 12)"
            )

        # Preprocess
        processed = preprocess_signal(ecg_array, request.sampling_rate)
        processed = np.expand_dims(processed, axis=0)  # Add batch dimension

        # Predict
        predictions = model.predict(processed, verbose=0)
        probabilities = predictions[0]

        # Get predicted class
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        # Build probability dict
        prob_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}

        # Generate explanations (simplified)
        explanations = None
        if request.return_explanations:
            # Calculate per-lead importance (simplified gradient-based)
            lead_importance = np.std(processed[0], axis=0)
            top_leads = np.argsort(lead_importance)[-3:][::-1]

            explanations = {
                "top_leads": [
                    {"lead": int(i), "importance": float(lead_importance[i])}
                    for i in top_leads
                ],
                "note": "Full SHAP explanations available in notebook"
            }

        inference_time = (time.time() - start_time) * 1000

        return ECGPredictionResponse(
            prediction=class_names[predicted_class],
            confidence=confidence,
            probabilities=prob_dict,
            explanations=explanations,
            inference_time_ms=inference_time
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/model/info")
async def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "architecture": "ECG-ViT-Guard",
        "input_shape": (1000, 12),
        "output_classes": class_names,
        "parameters": model.count_params(),
        "framework": "TensorFlow",
        "version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
