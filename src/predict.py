from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "status_stok_h1.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

STATUS_LABEL = {
    "AMAN": "Aman",
    "MENIPIS": "Menipis",
    "SEGERA_BELI": "Segera beli",
}


@lru_cache(maxsize=1)
def get_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model belum ada. Jalankan `python -m src.train_compare` dulu."
        )
    return joblib.load(MODEL_PATH)


def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict(features: dict) -> dict:
    pipeline = get_pipeline()
    frame = pd.DataFrame([features])
    expected = getattr(pipeline.named_steps.get("preprocess"), "feature_names_in_", None)
    if expected is not None:
        # Kolom yang tidak dikirim klien diisi NaN; imputer di pipeline menanganinya.
        frame = frame.reindex(columns=list(expected))
    probabilities = pipeline.predict_proba(frame)[0]
    classes = pipeline.classes_
    status = str(pipeline.predict(frame)[0])
    ranked = sorted(
        ({"status": str(c), "label": STATUS_LABEL.get(str(c), str(c)), "probability": round(float(p), 4)}
         for c, p in zip(classes, probabilities)),
        key=lambda item: item["probability"],
        reverse=True,
    )
    return {
        "status": status,
        "label": STATUS_LABEL.get(status, status),
        "confidence": ranked[0]["probability"],
        "probabilities": ranked,
    }
