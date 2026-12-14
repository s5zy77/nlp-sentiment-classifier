"""FastAPI inference service for Customer Feedback Sentiment & Urgency/Intent classification.

Exposes:
  - GET  /health  : Liveness & loaded model metadata check
  - POST /predict : Single-text inference with calibrated confidence scores
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_text  # noqa: E402, F401

MODELS_DIR = PROJECT_ROOT / "models"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
INTENT_MODEL_PATH = MODELS_DIR / "intent_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_REGISTRY: Dict[str, Any] = {}


class PredictRequest(BaseModel):
    """Input payload for single-text feedback classification."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Raw unstructured customer feedback or support ticket message.",
        examples=["We were double-charged $490 on our corporate card after switching plans!"],
    )
    include_preprocessed: bool = Field(
        default=False,
        description="Whether to include normalized/lemmatized tokens in the response.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Input `text` must contain non-whitespace characters.")
        return value


class PredictionDetail(BaseModel):
    """Predicted label along with full class probability distribution."""

    label: str = Field(..., description="Top predicted class label.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated confidence for top label.")
    probabilities: Dict[str, float] = Field(
        ..., description="Per-class probability scores summing to 1.0."
    )


class PredictResponse(BaseModel):
    """Structured sentiment and urgency/intent prediction payload."""

    sentiment: PredictionDetail
    urgency_intent: PredictionDetail
    escalation_recommended: bool = Field(
        ...,
        description="True when urgency_intent is `high_escalation` or escalation probability >= 0.35.",
    )
    preprocessed_text: Optional[str] = Field(
        default=None,
        description="Cleaned token string produced by `src.preprocess` when requested.",
    )


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    models_loaded: bool
    model_version: str
    sentiment_classes: List[str]
    intent_classes: List[str]


def load_artifacts() -> None:
    """Load serialized Scikit-learn pipelines and metadata into memory."""
    if not SENTIMENT_MODEL_PATH.exists() or not INTENT_MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifacts missing in {MODELS_DIR}. Run `python src/train.py` before starting the API."
        )

    MODEL_REGISTRY["sentiment"] = joblib.load(SENTIMENT_MODEL_PATH)
    MODEL_REGISTRY["intent"] = joblib.load(INTENT_MODEL_PATH)

    if METADATA_PATH.exists():
        MODEL_REGISTRY["metadata"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        MODEL_REGISTRY["metadata"] = {
            "model_version": "1.0.0",
            "sentiment_classes": list(MODEL_REGISTRY["sentiment"].classes_),
            "intent_classes": list(MODEL_REGISTRY["intent"].classes_),
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML pipelines once at server startup."""
    load_artifacts()
    yield
    MODEL_REGISTRY.clear()


app = FastAPI(
    title="Customer Feedback Sentiment & Intent Classifier API",
    description="Lightweight TF-IDF + Scikit-learn REST service for customer feedback triage.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    """Return service health and loaded model metadata."""
    loaded = "sentiment" in MODEL_REGISTRY and "intent" in MODEL_REGISTRY
    meta = MODEL_REGISTRY.get("metadata", {})
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        models_loaded=loaded,
        model_version=str(meta.get("model_version", "unknown")),
        sentiment_classes=list(meta.get("sentiment_classes", [])),
        intent_classes=list(meta.get("intent_classes", [])),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict_feedback(payload: PredictRequest) -> PredictResponse:
    """Classify customer feedback into sentiment and urgency/intent tiers."""
    if "sentiment" not in MODEL_REGISTRY or "intent" not in MODEL_REGISTRY:
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    sentiment_pipe = MODEL_REGISTRY["sentiment"]
    intent_pipe = MODEL_REGISTRY["intent"]

    texts = [payload.text]

    sent_probs_arr = sentiment_pipe.predict_proba(texts)[0]
    sent_classes = list(sentiment_pipe.classes_)
    sent_prob_map = {cls: round(float(p), 4) for cls, p in zip(sent_classes, sent_probs_arr)}
    top_sent_idx = int(sent_probs_arr.argmax())
    top_sent_label = sent_classes[top_sent_idx]
    top_sent_conf = round(float(sent_probs_arr[top_sent_idx]), 4)

    intent_probs_arr = intent_pipe.predict_proba(texts)[0]
    intent_classes = list(intent_pipe.classes_)
    intent_prob_map = {cls: round(float(p), 4) for cls, p in zip(intent_classes, intent_probs_arr)}
    top_intent_idx = int(intent_probs_arr.argmax())
    top_intent_label = intent_classes[top_intent_idx]
    top_intent_conf = round(float(intent_probs_arr[top_intent_idx]), 4)

    escalation_prob = intent_prob_map.get("high_escalation", 0.0)
    escalation_flag = top_intent_label == "high_escalation" or escalation_prob >= 0.35

    return PredictResponse(
        sentiment=PredictionDetail(
            label=top_sent_label,
            confidence=top_sent_conf,
            probabilities=sent_prob_map,
        ),
        urgency_intent=PredictionDetail(
            label=top_intent_label,
            confidence=top_intent_conf,
            probabilities=intent_prob_map,
        ),
        escalation_recommended=escalation_flag,
        preprocessed_text=preprocess_text(payload.text) if payload.include_preprocessed else None,
    )
