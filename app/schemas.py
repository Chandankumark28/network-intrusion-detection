"""Request / response models (validated by Pydantic)."""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, field_validator


def _check(rec: dict[str, float | None], where: str = "") -> None:
    bad = [k for k, v in rec.items() if v is not None and not math.isfinite(v)]
    if bad:
        raise ValueError(f"{where}non-finite values for {bad[:10]}")


class PredictRequest(BaseModel):
    features: dict[str, float | None] = Field(
        ..., description="Flow features keyed by CICIDS2017 column name (GET /model-info lists them). null = value not available.")
    model: str | None = Field(None, description="random_forest (default) or tf_dnn")
    true_label: str | None = Field(None, max_length=64, description="Optional known label, for checking the prediction")
    source: str = Field("api", pattern="^(api|manual|sample)$")

    @field_validator("features")
    @classmethod
    def valid(cls, v):
        if not v:
            raise ValueError("features must not be empty")
        _check(v)
        return v


class BatchRequest(BaseModel):
    records: list[dict[str, float | None]] = Field(..., min_length=1)
    model: str | None = None

    @field_validator("records")
    @classmethod
    def valid(cls, v):
        for i, rec in enumerate(v):
            _check(rec, f"record {i + 1}: ")
        return v


class Prediction(BaseModel):
    id: int | None = None
    predicted_class: str
    is_malicious: bool
    attack_category: str
    category_description: str
    confidence: float
    class_probabilities: dict[str, float]
    threat_risk_score: float
    severity: str
    is_anomaly: bool
    cluster_id: int
    recommended_action: str
    model: str
    true_label: str | None = None
    correct: bool | None = None
    latency_ms: float | None = None


class BatchResponse(BaseModel):
    batch_id: int | None = None
    count: int
    malicious: int
    model: str
    latency_ms: float
    accuracy_vs_labels: float | None = None
    by_category: dict[str, int]
    predictions: list[Prediction]
