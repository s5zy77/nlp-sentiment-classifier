# nlp-sentiment-classifier

A lightweight, production-ready NLP pipeline and REST API for classifying unstructured customer feedback across **sentiment** (`positive`, `neutral`, `negative`) and **urgency/intent tiers** (`low`, `medium`, `high_escalation`, `billing_issue`, `bug_report`) using **Python**, **Scikit-learn**, **TF-IDF**, and **FastAPI**.

## Repository Structure

```text
nlp-sentiment-classifier/
├── app/
│   ├── __init__.py
│   └── main.py                  # FastAPI REST service (GET /health, POST /predict)
├── data/
│   ├── __init__.py
│   ├── generate_feedback.py     # Deterministic synthetic feedback generator with class imbalance
│   └── customer_feedback.csv    # 1,200 labeled customer feedback records
├── models/
│   ├── .gitkeep
│   ├── sentiment_pipeline.joblib
│   ├── intent_pipeline.joblib
│   └── model_metadata.json
├── reports/
│   └── error_analysis.md        # Holdout classification metrics, confusion matrices & error log
├── src/
│   ├── __init__.py
│   ├── preprocess.py            # Custom regex cleaning, lemmatization/stemming & stop-word filter
│   ├── train.py                 # TF-IDF + class-weighted classifier training & serialization
│   └── error_analysis.py        # Evaluation diagnostics & Markdown report generator
├── .gitignore
├── requirements.txt
└── README.md
Setup & Local Execution
1. Create a Virtual Environment & Install Dependencies
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
2. Generate Dataset, Train Models & Run Error Analysis
# 1. Generate realistic imbalanced customer feedback dataset (data/customer_feedback.csv)
python data/generate_feedback.py

# 2. Train TF-IDF + class-weighted classifiers and save artifacts to models/
python src/train.py

# 3. Generate classification report, confusion matrices, and error log in reports/error_analysis.md
python src/error_analysis.py
3. Start the FastAPI Inference Server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Interactive OpenAPI documentation is available at http://localhost:8000/docs.
API Usage Examples
Health Check (GET /health)
curl -s http://localhost:8000/health | python -m json.tool

Sample Response:

{
  "status": "healthy",
  "models_loaded": true,
  "model_version": "1.0.0",
  "sentiment_classes": ["negative", "neutral", "positive"],
  "intent_classes": ["billing_issue", "bug_report", "high_escalation", "low", "medium"]
}
Predict Sentiment & Urgency/Intent (POST /predict)
Using curl
curl -s -X POST "http://localhost:8000/predict"   -H "Content-Type: application/json"   -d '{
    "text": "PRODUCTION OUTAGE: Entire workspace is down with 503 errors for 45 minutes—our SLA is breached!",
    "include_preprocessed": true
  }' | python -m json.tool

Sample Response:

{
  "sentiment": {
    "label": "negative",
    "confidence": 0.9912,
    "probabilities": {
      "negative": 0.9912,
      "neutral": 0.0049,
      "positive": 0.0039
    }
  },
  "urgency_intent": {
    "label": "high_escalation",
    "confidence": 0.9648,
    "probabilities": {
      "billing_issue": 0.0061,
      "bug_report": 0.0142,
      "high_escalation": 0.9648,
      "low": 0.0073,
      "medium": 0.0076
    }
  },
  "escalation_recommended": true,
  "preprocessed_text": "production outage ! __emph__ entire workspace down __http_503__ error 45 minute sla breach !"
}
Using Python (httpx / requests)
import httpx

response = httpx.post(
    "http://localhost:8000/predict",
    json={
        "text": "We were double-charged $490 on our corporate card after switching to annual billing!",
        "include_preprocessed": False,
    },
    timeout=10.0,
)
response.raise_for_status()
print(response.json())
Architecture & Class-Imbalance Design Decisions
Domain-Aware Preprocessing (src/preprocess.py):
Standard stop-word lists strip words like not, no, never, down, and again, which destroys sentiment polarity and outage detection. Our stop-word filter explicitly retains negation and directional cues.
High-cardinality entities (URLs, emails, invoice IDs, currency amounts, API paths) are normalized to semantic placeholders (__currency_amount__, __ticket_ref__, __api_endpoint__), while HTTP 4xx/5xx codes become explicit diagnostic tokens (__http_500__, __http_503__).
Handling Realistic Class Imbalance (src/train.py):
Customer support datasets naturally skew toward low urgency (~58%) while high_escalation (~5%), billing_issue (~8%), and bug_report (~11%) form a critical minority tail.
Both LogisticRegression (sentiment) and CalibratedClassifierCV(LinearSVC) (urgency/intent) use class_weight="balanced" to penalize minority-class mistakes proportionally to inverse class frequency.
Documented Error & Trade-Off Analysis (reports/error_analysis.md):
Precision vs. Recall on Minority Tiers: Inverse-frequency weighting maximizes recall on rare high_escalation and bug_report tickets so severe outages are never silently dropped into a low-priority queue, at the trade-off of occasional false positives on strongly worded medium complaints.
Sarcasm & Mixed-Sentiment Clauses: Tickets combining positive framing with a defect or billing complaint (e.g., "Love the product overall, HOWEVER our card was charged twice") create competing lexical weights in bag-of-n-grams space.
Probability-Threshold Escalation: In app/main.py, escalation_recommended triggers whenever urgency_intent == "high_escalation" or P(high_escalation) >= 0.35, hedging against boundary confusion between bug_report and high_escalation.
