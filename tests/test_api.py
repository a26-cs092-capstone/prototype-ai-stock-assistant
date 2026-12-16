from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.features import DROP_COLUMNS
from src.main import app

client = TestClient(app)
ROOT = Path(__file__).resolve().parent.parent


def sample_features() -> dict:
    row = pd.read_csv(ROOT / "data" / "test.csv").iloc[0].to_dict()
    return {
        key: (None if pd.isna(value) else value)
        for key, value in row.items()
        if key not in DROP_COLUMNS
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["chosen_model"] in {"Logistic Regression", "Random Forest"}


def test_predict():
    response = client.post("/predict", json={"features": sample_features()})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"AMAN", "MENIPIS", "SEGERA_BELI"}
    assert 0 <= body["confidence"] <= 1


def test_assistant_fallback():
    response = client.post(
        "/assistant",
        json={
            "question": "Bahan ini perlu dibeli besok?",
            "features": {"days_of_stock": 1.2, "closing_stock": 2.5, "stock_unit": "kg"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["provider"] in {"llm", "fallback"}
