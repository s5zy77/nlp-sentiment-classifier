"""Model training script for Customer Feedback Sentiment & Urgency/Intent classification.

Trains two dedicated TF-IDF + linear classification pipelines with class-imbalance
handling (`class_weight='balanced'`):
  1. Sentiment Classifier (`positive`, `neutral`, `negative`) -> LogisticRegression
  2. Urgency/Intent Classifier (`low`, `medium`, `high_escalation`, `billing_issue`, `bug_report`)
     -> CalibratedClassifierCV(LinearSVC) so both crisp linear margins and calibrated
        confidence probabilities are available at inference time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Ensure project root is importable when executed as `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_tokens  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "customer_feedback.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create a TF-IDF vectorizer with custom domain tokenizer and (1, 2) n-grams."""
    return TfidfVectorizer(
        tokenizer=preprocess_tokens,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,  # Handled deterministically inside preprocess_tokens
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        max_features=8000,
    )


def build_sentiment_pipeline() -> Pipeline:
    """Build TF-IDF + class-weighted Logistic Regression pipeline for sentiment."""
    return Pipeline(
        steps=[
            ("tfidf", build_tfidf_vectorizer()),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_intent_pipeline() -> Pipeline:
    """Build TF-IDF + class-weighted calibrated LinearSVC pipeline for urgency/intent."""
    base_svc = LinearSVC(
        C=0.8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    calibrated_svc = CalibratedClassifierCV(
        estimator=base_svc,
        cv=5,
        method="sigmoid",
    )
    return Pipeline(
        steps=[
            ("tfidf", build_tfidf_vectorizer()),
            ("clf", calibrated_svc),
        ]
    )


def load_and_split_data(
    data_path: Path = DATA_PATH,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load dataset and perform stratified train/test split on combined target label."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python data/generate_feedback.py` first."
        )

    df = pd.read_csv(data_path)
    df["feedback_text"] = df["feedback_text"].fillna("").astype(str)
    # Stratify jointly on sentiment + urgency_intent so rare tiers appear proportionally in test
    strat_key = df["sentiment"] + "__" + df["urgency_intent"]
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_key,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def train_and_save(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Train both classifiers, evaluate on holdout set, and serialize artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_and_split_data(data_path=data_path)

    X_train = train_df["feedback_text"].tolist()
    X_test = test_df["feedback_text"].tolist()

    # 1. Sentiment Model
    sentiment_pipeline = build_sentiment_pipeline()
    sentiment_pipeline.fit(X_train, train_df["sentiment"])
    sent_preds = sentiment_pipeline.predict(X_test)
    sent_macro_f1 = float(f1_score(test_df["sentiment"], sent_preds, average="macro"))

    # 2. Urgency/Intent Model
    intent_pipeline = build_intent_pipeline()
    intent_pipeline.fit(X_train, train_df["urgency_intent"])
    intent_preds = intent_pipeline.predict(X_test)
    intent_macro_f1 = float(f1_score(test_df["urgency_intent"], intent_preds, average="macro"))

    # Persist artifacts
    sentiment_model_path = models_dir / "sentiment_pipeline.joblib"
    intent_model_path = models_dir / "intent_pipeline.joblib"
    metadata_path = models_dir / "model_metadata.json"

    joblib.dump(sentiment_pipeline, sentiment_model_path)
    joblib.dump(intent_pipeline, intent_model_path)

    metadata: Dict[str, Any] = {
        "model_version": "1.0.0",
        "random_state": RANDOM_STATE,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "sentiment_classes": list(sentiment_pipeline.classes_),
        "intent_classes": list(intent_pipeline.classes_),
        "metrics": {
            "sentiment_macro_f1": round(sent_macro_f1, 4),
            "intent_macro_f1": round(intent_macro_f1, 4),
        },
        "artifacts": {
            "sentiment_pipeline": str(sentiment_model_path.name),
            "intent_pipeline": str(intent_model_path.name),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== Sentiment Classification (Holdout Test Set) ===")
    print(classification_report(test_df["sentiment"], sent_preds, digits=4))

    print("=== Urgency / Intent Classification (Holdout Test Set) ===")
    print(classification_report(test_df["urgency_intent"], intent_preds, digits=4))

    print(f"Saved model artifacts to {models_dir}/")
    return metadata


if __name__ == "__main__":
    train_and_save()
