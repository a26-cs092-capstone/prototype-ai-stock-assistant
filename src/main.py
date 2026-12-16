from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .llm import explain, llm_configured
from .predict import get_metrics, predict
from .schemas import AssistantRequest, AssistantResponse, PredictRequest

app = FastAPI(
    title="AI Stock Assistant - Kedai Bang Jun",
    description="Prediksi status stok H+1 dan penjelasan stok untuk UMKM Kedai Bang Jun.",
    version="0.1.0",
)

origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "service": "ai-stock-assistant", "llm_configured": llm_configured()}


@app.get("/model/info")
def model_info() -> dict:
    metrics = get_metrics()
    return {
        "chosen_model": metrics.get("chosen_model"),
        "selection_metric": metrics.get("selection_metric"),
        "classes": metrics.get("classes", []),
        "results": metrics.get("results", []),
    }


@app.post("/predict")
def predict_status(payload: PredictRequest) -> dict:
    try:
        return predict(payload.features)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/assistant", response_model=AssistantResponse)
def assistant(payload: AssistantRequest) -> AssistantResponse:
    prediction = None
    if payload.features:
        try:
            prediction = predict(payload.features)
        except FileNotFoundError:
            prediction = None
    result = explain(payload.question, prediction, payload.features, payload.stock_summary)
    return AssistantResponse(prediction=prediction, **result)
