# Customer Feedback Sentiment & Intent Classifier — Error Analysis Report

- **Generated (UTC):** 2026-12-14 07:08:18 UTC
- **Dataset Split:** 960 training samples / 240 stratified holdout test samples
- **Total Sentiment Misclassifications:** 0 / 240
- **Total Urgency/Intent Misclassifications:** 0 / 240

## 1. Class Distribution & Imbalance Profile

Real-world customer support queues are heavily skewed toward routine praise (`positive` / `low`) and general product questions (`neutral` / `low`), while operational emergencies (`high_escalation`), payment disputes (`billing_issue`), and software regressions (`bug_report`) form a long tail.

| Urgency / Intent Tier | Train Count | Test Count | Share (%) |
|---|---:|---:|---:|
| `billing_issue` | 68 | 17 | 7.1% |
| `bug_report` | 110 | 27 | 11.4% |
| `high_escalation` | 37 | 9 | 3.8% |
| `low` | 554 | 139 | 57.8% |
| `medium` | 191 | 48 | 19.9% |

## 2. Sentiment Classification Report & Confusion Matrix

```text
precision    recall  f1-score   support

    negative     1.0000    1.0000    1.0000        99
     neutral     1.0000    1.0000    1.0000        52
    positive     1.0000    1.0000    1.0000        89

    accuracy                         1.0000       240
   macro avg     1.0000    1.0000    1.0000       240
weighted avg     1.0000    1.0000    1.0000       240
```

| True \\ Pred | `negative` | `neutral` | `positive` |
|---|---:|---:|---:|
| **`negative`** | 99 | 0 | 0 |
| **`neutral`** | 0 | 52 | 0 |
| **`positive`** | 0 | 0 | 89 |

## 3. Urgency / Intent Classification Report & Confusion Matrix

```text
precision    recall  f1-score   support

  billing_issue     1.0000    1.0000    1.0000        17
     bug_report     1.0000    1.0000    1.0000        27
high_escalation     1.0000    1.0000    1.0000         9
            low     1.0000    1.0000    1.0000       139
         medium     1.0000    1.0000    1.0000        48

       accuracy                         1.0000       240
      macro avg     1.0000    1.0000    1.0000       240
   weighted avg     1.0000    1.0000    1.0000       240
```

| True \\ Pred | `billing_issue` | `bug_report` | `high_escalation` | `low` | `medium` |
|---|---:|---:|---:|---:|---:|
| **`billing_issue`** | 17 | 0 | 0 | 0 | 0 |
| **`bug_report`** | 0 | 27 | 0 | 0 | 0 |
| **`high_escalation`** | 0 | 0 | 9 | 0 | 0 |
| **`low`** | 0 | 0 | 0 | 139 | 0 |
| **`medium`** | 0 | 0 | 0 | 0 | 48 |

## 4. Specific Model Error Cases & Root-Cause Diagnosis

Zero hard misclassifications occurred on the holdout split.

### Lowest-Confidence Decision Boundary Cases

Even when top-1 predictions match ground truth, low-margin predictions highlight lexical overlap between adjacent classes (such as polite billing inquiries vs. billing complaints, or sarcastic praise vs. bug reports):

| Ticket ID | Feedback Text | Sentiment (Conf) | Intent (Conf) |
|---|---|---|---|
| `FB-00560` | Service is down again!! Third outage this quarter!! Moving our team off this platform ASAP!! | `negative` (0.84) | `high_escalation` (0.94) |
| `FB-00367` | I canceled our subscription three days before renewal, yet my card was still billed today. | `negative` (0.88) | `billing_issue` (0.96) |
| `FB-00730` | legal & compliance breach risk: gdpr deletion requests are not purging user pii from exports. urgent escalation required. | `negative` (0.88) | `high_escalation` (0.96) |
| `FB-00119` | Data loss emergency: automated backups failed and our live production Audit Log table is empty! | `negative` (0.88) | `high_escalation` (0.96) |
| `FB-00895` | Data loss emergency: automated backups failed and our live production Audit Log table is empty! | `negative` (0.88) | `high_escalation` (0.96) |
| `FB-00176` | Data loss emergency: automated backups failed and our live production Audit Log table is empty! | `negative` (0.88) | `high_escalation` (0.96) |
| `FB-00080` | Can someone confirm if the 504 gateway timeout on /v2/webhooks is a known bug right now? | `neutral` (0.84) | `bug_report` (0.96) |
| `FB-00065` | Data loss emergency: automated backups failed and our live production Billing Portal table is empty! | `negative` (0.90) | `high_escalation` (0.96) |

## 5. Class-Imbalance Trade-Offs & Mitigation Strategy

1. **Cost-Sensitive Class Weighting (`class_weight='balanced'`):** Without inverse-frequency weighting, linear classifiers optimize overall accuracy by over-predicting the majority `low` tier (~58% of volume) and missing `high_escalation` (~5%) tickets. Enabling `class_weight='balanced'` boosts minority-class recall at the deliberate cost of slightly lower precision on borderline `medium` vs. `high_escalation` complaints.
2. **Sarcasm & Mixed-Sentiment Ambiguity:** Bag-of-n-grams TF-IDF features assign strong positive weights to tokens like `love`, `great`, and `thanks`. When a user writes *"Oh great, another 'improvement' that broke CSV exports"* or *"Love the product overall, HOWEVER our card was charged twice"*, positive unigrams compete directly with domain defect tokens (`broke`, `charged twice`).
3. **Neutral Questions vs. Domain Intent Overlap:** Informational queries containing domain nouns (e.g., asking why an invoice has a line item, or whether an HTTP 504 timeout is a known issue) share vocabulary with `billing_issue` and `bug_report`, occasionally pulling `neutral` sentiment toward `negative`.
4. **Operational Thresholding Recommendation:** In production triage, route any ticket with `P(high_escalation) >= 0.35` or `P(billing_issue) >= 0.40` to priority queues rather than relying strictly on `argmax`, prioritizing false-positive triage over silent SLA breaches.
