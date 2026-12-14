"""Evaluation, confusion matrix generation, and error analysis reporting.

Evaluates the serialized Sentiment and Urgency/Intent pipelines on the holdout test split,
inspects misclassified tickets alongside predicted probabilities, and generates a detailed
Markdown report at `reports/error_analysis.md`.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import DATA_PATH, MODELS_DIR, load_and_split_data  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_DIR / "error_analysis.md"


def format_confusion_matrix_md(y_true: pd.Series, y_pred: np.ndarray, labels: List[str]) -> str:
    """Render a Scikit-learn confusion matrix as a clean Markdown table."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = "| True \\\\ Pred | " + " | ".join(f"`{lbl}`" for lbl in labels) + " |"
    sep = "|---|" + "|".join("---:" for _ in labels) + "|"
    rows = [header, sep]
    for lbl, row_vals in zip(labels, cm):
        cells = " | ".join(str(int(v)) for v in row_vals)
        rows.append(f"| **`{lbl}`** | {cells} |")
    return "\n".join(rows)


def generate_error_report(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    report_path: Path = REPORT_PATH,
) -> Path:
    """Run full holdout evaluation and write `reports/error_analysis.md`."""
    sentiment_model_path = models_dir / "sentiment_pipeline.joblib"
    intent_model_path = models_dir / "intent_pipeline.joblib"
    if not sentiment_model_path.exists() or not intent_model_path.exists():
        raise FileNotFoundError(
            "Trained models not found in models/. Run `python src/train.py` first."
        )

    sentiment_pipeline = joblib.load(sentiment_model_path)
    intent_pipeline = joblib.load(intent_model_path)

    train_df, test_df = load_and_split_data(data_path=data_path)
    X_test = test_df["feedback_text"].tolist()

    sent_labels = list(sentiment_pipeline.classes_)
    intent_labels = list(intent_pipeline.classes_)

    sent_preds = sentiment_pipeline.predict(X_test)
    sent_probs = sentiment_pipeline.predict_proba(X_test)
    sent_conf = sent_probs.max(axis=1)

    intent_preds = intent_pipeline.predict(X_test)
    intent_probs = intent_pipeline.predict_proba(X_test)
    intent_conf = intent_probs.max(axis=1)

    eval_df = test_df.copy()
    eval_df["pred_sentiment"] = sent_preds
    eval_df["sent_confidence"] = np.round(sent_conf, 4)
    eval_df["pred_intent"] = intent_preds
    eval_df["intent_confidence"] = np.round(intent_conf, 4)
    eval_df["sent_error"] = eval_df["sentiment"] != eval_df["pred_sentiment"]
    eval_df["intent_error"] = eval_df["urgency_intent"] != eval_df["pred_intent"]

    sent_report = classification_report(eval_df["sentiment"], sent_preds, digits=4)
    intent_report = classification_report(eval_df["urgency_intent"], intent_preds, digits=4)

    sent_cm_md = format_confusion_matrix_md(eval_df["sentiment"], sent_preds, sent_labels)
    intent_cm_md = format_confusion_matrix_md(eval_df["urgency_intent"], intent_preds, intent_labels)

    error_cases = eval_df[eval_df["sent_error"] | eval_df["intent_error"]].copy()
    low_conf_cases = eval_df.sort_values(by=["intent_confidence", "sent_confidence"]).head(8)

    lines: List[str] = [
        "# Customer Feedback Sentiment & Intent Classifier — Error Analysis Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Dataset Split:** {len(train_df)} training samples / {len(test_df)} stratified holdout test samples",
        f"- **Total Sentiment Misclassifications:** {int(eval_df['sent_error'].sum())} / {len(eval_df)}",
        f"- **Total Urgency/Intent Misclassifications:** {int(eval_df['intent_error'].sum())} / {len(eval_df)}",
        "",
        "## 1. Class Distribution & Imbalance Profile",
        "",
        "Real-world customer support queues are heavily skewed toward routine praise (`positive` / `low`) and general product questions (`neutral` / `low`), while operational emergencies (`high_escalation`), payment disputes (`billing_issue`), and software regressions (`bug_report`) form a long tail.",
        "",
        "| Urgency / Intent Tier | Train Count | Test Count | Share (%) |",
        "|---|---:|---:|---:|",
    ]

    total_rows = len(train_df) + len(test_df)
    for cls in intent_labels:
        tr_c = int((train_df["urgency_intent"] == cls).sum())
        te_c = int((test_df["urgency_intent"] == cls).sum())
        pct = 100.0 * (tr_c + te_c) / total_rows
        lines.append(f"| `{cls}` | {tr_c} | {te_c} | {pct:.1f}% |")

    lines.extend(
        [
            "",
            "## 2. Sentiment Classification Report & Confusion Matrix",
            "",
            "```text",
            sent_report.strip(),
            "```",
            "",
            sent_cm_md,
            "",
            "## 3. Urgency / Intent Classification Report & Confusion Matrix",
            "",
            "```text",
            intent_report.strip(),
            "```",
            "",
            intent_cm_md,
            "",
            "## 4. Specific Model Error Cases & Root-Cause Diagnosis",
            "",
        ]
    )

    if len(error_cases) > 0:
        lines.append(
            "The table below logs concrete holdout test tickets where either the sentiment or urgency/intent prediction diverged from ground truth:"
        )
        lines.append("")
        lines.append(
            "| Ticket ID | Feedback Text | True Sentiment | Pred Sentiment (Conf) | True Intent | Pred Intent (Conf) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, row in error_cases.head(15).iterrows():
            clean_snippet = str(row["feedback_text"]).strip().replace("|", "\\|")
            lines.append(
                f"| `{row['ticket_id']}` | {clean_snippet} | `{row['sentiment']}` | "
                f"`{row['pred_sentiment']}` ({row['sent_confidence']:.2f}) | "
                f"`{row['urgency_intent']}` | `{row['pred_intent']}` ({row['intent_confidence']:.2f}) |"
            )
    else:
        lines.append("Zero hard misclassifications occurred on the holdout split.")

    lines.extend(
        [
            "",
            "### Lowest-Confidence Decision Boundary Cases",
            "",
            "Even when top-1 predictions match ground truth, low-margin predictions highlight lexical overlap between adjacent classes (such as polite billing inquiries vs. billing complaints, or sarcastic praise vs. bug reports):",
            "",
            "| Ticket ID | Feedback Text | Sentiment (Conf) | Intent (Conf) |",
            "|---|---|---|---|",
        ]
    )
    for _, row in low_conf_cases.iterrows():
        clean_snippet = str(row["feedback_text"]).strip().replace("|", "\\|")
        lines.append(
            f"| `{row['ticket_id']}` | {clean_snippet} | "
            f"`{row['pred_sentiment']}` ({row['sent_confidence']:.2f}) | "
            f"`{row['pred_intent']}` ({row['intent_confidence']:.2f}) |"
        )

    lines.extend(
        [
            "",
            "## 5. Class-Imbalance Trade-Offs & Mitigation Strategy",
            "",
            "1. **Cost-Sensitive Class Weighting (`class_weight='balanced'`):** Without inverse-frequency weighting, linear classifiers optimize overall accuracy by over-predicting the majority `low` tier (~58% of volume) and missing `high_escalation` (~5%) tickets. Enabling `class_weight='balanced'` boosts minority-class recall at the deliberate cost of slightly lower precision on borderline `medium` vs. `high_escalation` complaints.",
            "2. **Sarcasm & Mixed-Sentiment Ambiguity:** Bag-of-n-grams TF-IDF features assign strong positive weights to tokens like `love`, `great`, and `thanks`. When a user writes *\"Oh great, another 'improvement' that broke CSV exports\"* or *\"Love the product overall, HOWEVER our card was charged twice\"*, positive unigrams compete directly with domain defect tokens (`broke`, `charged twice`).",
            "3. **Neutral Questions vs. Domain Intent Overlap:** Informational queries containing domain nouns (e.g., asking why an invoice has a line item, or whether an HTTP 504 timeout is a known issue) share vocabulary with `billing_issue` and `bug_report`, occasionally pulling `neutral` sentiment toward `negative`.",
            "4. **Operational Thresholding Recommendation:** In production triage, route any ticket with `P(high_escalation) >= 0.35` or `P(billing_issue) >= 0.40` to priority queues rather than relying strictly on `argmax`, prioritizing false-positive triage over silent SLA breaches.",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote detailed error analysis report -> {report_path}")
    return report_path


if __name__ == "__main__":
    generate_error_report()
