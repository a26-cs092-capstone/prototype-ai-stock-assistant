from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_COLUMNS, split_xy

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"


def build_preprocessor(numeric_columns: list[str]) -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, numeric_columns),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ])


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1,
        ),
    }


def evaluate(name: str, pipeline: Pipeline, x_test, y_test) -> dict:
    prediction = pipeline.predict(x_test)
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, prediction), 4),
        "macro_f1": round(f1_score(y_test, prediction, average="macro"), 4),
        "macro_precision": round(precision_score(y_test, prediction, average="macro", zero_division=0), 4),
        "macro_recall": round(recall_score(y_test, prediction, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_test, prediction, average="weighted"), 4),
        "report": classification_report(y_test, prediction, output_dict=True, zero_division=0),
    }


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    x_train, y_train = split_xy(train)
    x_test, y_test = split_xy(test)

    numeric_columns = [c for c in x_train.columns if c not in CATEGORICAL_COLUMNS]

    results = []
    best = None
    for name, model in candidate_models().items():
        pipeline = Pipeline([
            ("preprocess", build_preprocessor(numeric_columns)),
            ("classifier", model),
        ])
        pipeline.fit(x_train, y_train)
        metrics = evaluate(name, pipeline, x_test, y_test)
        results.append(metrics)
        print(f"{name}: accuracy={metrics['accuracy']} macro_f1={metrics['macro_f1']}")
        if best is None or metrics["macro_f1"] > best[1]["macro_f1"]:
            best = (name, metrics, pipeline)

    name, metrics, pipeline = best
    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODELS / "status_stok_h1.joblib")
    summary = {
        "chosen_model": name,
        "selection_metric": "macro_f1",
        "reason": (
            "Macro F1 dipilih karena kelas SEGERA_BELI paling sedikit; accuracy saja "
            "akan menutupi model yang buruk di kelas langka."
        ),
        "classes": sorted(y_train.unique().tolist()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "results": [
            {k: v for k, v in result.items() if k != "report"} for result in results
        ],
        "chosen_report": metrics["report"],
    }
    (MODELS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"model terpilih: {name}")


if __name__ == "__main__":
    main()
