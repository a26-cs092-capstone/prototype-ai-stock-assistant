from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: dict[str, Any] = Field(
        default_factory=dict,
        description="Fitur snapshot harian; kolom yang kosong diimputasi oleh pipeline.",
    )


class AssistantRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    features: dict[str, Any] | None = None
    stock_summary: dict[str, Any] | None = Field(
        default=None,
        description="Ringkasan persediaan (jumlah per status, bahan kritis) dari frontend.",
    )


class AssistantResponse(BaseModel):
    answer: str
    provider: str
    model: str | None = None
    prediction: dict[str, Any] | None = None
    error: str | None = None
