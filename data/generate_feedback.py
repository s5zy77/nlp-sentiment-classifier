"""Synthetic yet realistic customer feedback dataset generator.

Creates `data/customer_feedback.csv` with realistic class imbalance across both
sentiment (`positive`, `neutral`, `negative`) and urgency/intent tiers
(`low`, `medium`, `high_escalation`, `billing_issue`, `bug_report`).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

SEED = 42

# Realistic class imbalance weights:
# Majority: low / neutral & positive; Minority: high_escalation, billing_issue, bug_report
SCENARIOS: List[Dict[str, object]] = [
    # 1. Positive + Low urgency (~34%)
    {
        "weight": 0.34,
        "sentiment": "positive",
        "intent": "low",
        "templates": [
            "Loving the new {feature}! Everything feels noticeably faster since last week's update.",
            "Shoutout to your support rep {name} for walking me through {feature} in under five minutes.",
            "Super clean onboarding flow. Imported our team workspace without a single hiccup.",
            "The {feature} export saved me at least two hours on my weekly reporting today, thank you!",
            "Been using the platform for six months now and uptime has been rock solid.",
            "Great improvements on the mobile layout—much easier to review tickets on the go.",
            "Just upgraded our workspace seats; checkout was smooth and features unlocked immediately.",
            "Really appreciate how intuitive the {feature} filters are compared to our old tool.",
            "Everything works as advertised. No complaints at all, keep up the great engineering!",
            "Fast response from customer care and clear documentation on {feature}. Five stars.",
            "The dark mode contrast update looks crisp and makes late-night triage way easier.",
            "Our whole ops team switched over this month and adoption has been effortless.",
        ],
    },
    # 2. Neutral + Low urgency (~24%)
    {
        "weight": 0.24,
        "sentiment": "neutral",
        "intent": "low",
        "templates": [
            "Is there a keyboard shortcut to archive multiple items at once in {feature}?",
            "Checking whether your annual plan includes SSO or if that requires Enterprise.",
            "Where can I download past PDF receipts for accounting audits?",
            "Does the API rate limit reset every minute or on a rolling 60-second window?",
            "Looking for documentation on how to map custom webhook fields to Slack notifications.",
            "Can an admin restrict {feature} permissions to read-only for external contractors?",
            "What time zone are the scheduled digest emails sent in by default?",
            "Just verifying if CSV imports support UTF-8 characters with accents.",
            "How many historical days of audit logs are retained on the Pro tier?",
            "Do you have an official Terraform provider or is configuration strictly via REST API?",
            "Wondering if there is a public roadmap item for custom dashboard widgets.",
            "Please confirm the IP allowlist ranges needed for our corporate firewall.",
        ],
    },
    # 3. Negative + Medium urgency (~18%)
    {
        "weight": 0.18,
        "sentiment": "negative",
        "intent": "medium",
        "templates": [
            "The {feature} search bar takes 8 to 10 seconds to return results whenever we filter by date.",
            "Notifications are arriving 20 minutes late today, which is slowing down our triage queue.",
            "It is frustrating that bulk CSV export still drops custom tags unless we select them manually.",
            "The new sidebar navigation hides {feature} behind three extra clicks—please make it pinnable.",
            "Session timeouts happen way too frequently; I get logged out every hour while drafting notes.",
            "Syncing with Google Calendar occasionally duplicates recurring events on Mondays.",
            "Pagination breaks when sorting {feature} by priority, forcing us to refresh the page.",
            "Mobile push alerts don't clear automatically after reading messages on desktop.",
            "The analytics chart truncates labels on smaller laptop screens, making it hard to read.",
            "Uploading attachments larger than 15MB fails silently without showing a size warning.",
        ],
    },
    # 4. Negative + Bug Report (~11%)
    {
        "weight": 0.11,
        "sentiment": "negative",
        "intent": "bug_report",
        "templates": [
            "CRITICAL BUG: Clicking Save on {feature} throws a 500 Internal Server Error and wipes my edits.",
            "App crashes immediately on iOS 18 whenever I open the {feature} tab after logging in.",
            "Webhook payload is sending null for `user_id` since v2.14 deployed this morning.",
            "Two-factor authentication loop: entering valid TOTP codes redirects right back to login.",
            "Memory leak in the desktop client—RAM spikes to 4GB after leaving {feature} open for an hour.",
            "Broken OAuth callback URL when signing in with Microsoft Entra ID; returns `invalid_state`.",
            "CSV importer crashes with `UnicodeDecodeError` even on standard UTF-8 files.",
            "API endpoint `/v2/reports` is returning HTTP 502 Bad Gateway on every GET request.",
        ],
    },
    # 5. Negative + Billing Issue (~8%)
    {
        "weight": 0.08,
        "sentiment": "negative",
        "intent": "billing_issue",
        "templates": [
            "We were double-charged $490 on our corporate card this month after switching to annual billing!",
            "I canceled our subscription three days before renewal, yet my card was still billed today.",
            "Our invoice shows seats for 25 users even though we removed 8 inactive members last cycle.",
            "Promo code `LAUNCH20` did not apply at checkout and we got billed the full non-discounted amount.",
            "Need an urgent refund—charged twice for invoice #INV-8841 due to a payment gateway timeout.",
            "Tax/VAT number was added to our billing profile, but the latest receipt still charged 20% VAT.",
            "Card update failed with 'do not honor' even though our bank confirmed no block exists.",
            "Downgraded from Business to Starter last week, yet our account was billed Business rates again.",
        ],
    },
    # 6. Negative + High Escalation (~5% - rare, high-stakes)
    {
        "weight": 0.05,
        "sentiment": "negative",
        "intent": "high_escalation",
        "templates": [
            "PRODUCTION OUTAGE: Entire workspace is down with 503 errors for 45 minutes—our SLA is breached!",
            "SECURITY ALERT: Another organization's records appeared briefly in our {feature} view. Escalate immediately!",
            "All customer records disappeared after the migration script ran. Need an executive engineer right now!",
            "Unacceptable downtime during our product launch—if this isn't resolved in 30 minutes we are canceling our enterprise contract.",
            "Data loss emergency: automated backups failed and our live production {feature} table is empty!",
            "Legal & compliance breach risk: GDPR deletion requests are not purging user PII from exports. Urgent escalation required.",
        ],
    },
]

# Edge-case / noisy realistic variants (sarcasm, mixed sentiment, neutral domain questions)
NOISY_OVERRIDES: List[Tuple[str, str, str]] = [
    ("Oh great, another 'improvement' that broke CSV exports right before board reporting. Thanks a lot.", "negative", "bug_report"),
    ("Love the product overall, HOWEVER our card was charged twice today and nobody answered chat.", "negative", "billing_issue"),
    ("Not mad, just need to know why invoice #9021 has an extra $120 line item attached.", "neutral", "billing_issue"),
    ("Service is down again. Third outage this quarter. Moving our team off this platform ASAP.", "negative", "high_escalation"),
    ("Can someone confirm if the 504 gateway timeout on /v2/webhooks is a known bug right now?", "neutral", "bug_report"),
    ("Thanks for fixing the login crash quickly! Everything is back online and running smoothly.", "positive", "low"),
]

FEATURES = [
    "Analytics Dashboard",
    "CSV Exporter",
    "Webhook Builder",
    "Team Permissions",
    "Audit Log",
    "Billing Portal",
    "Ticket Queue",
    "API Keys",
]

NAMES = ["Maya", "Liam", "Priya", "Carlos", "Hannah", "Devon"]


def inject_noise(text: str, rng: random.Random) -> str:
    """Apply subtle real-world text noise (casing, spacing, minor punctuation) to a subset of rows."""
    roll = rng.random()
    if roll < 0.08:
        text = text.lower()
    elif roll < 0.13:
        text = text.replace(".", "!!")
    if rng.random() < 0.10:
        text = f"  {text}  "
    return text


def generate_dataset(n_samples: int = 1200, seed: int = SEED) -> pd.DataFrame:
    """Generate a deterministic, imbalanced customer feedback dataset."""
    rng = random.Random(seed)
    weights = [float(s["weight"]) for s in SCENARIOS]

    rows = []
    for idx in range(1, n_samples + 1):
        if idx % 40 == 0:
            text, sentiment, intent = rng.choice(NOISY_OVERRIDES)
        else:
            scenario = rng.choices(SCENARIOS, weights=weights, k=1)[0]
            template = rng.choice(scenario["templates"])  # type: ignore[arg-type]
            text = template.format(
                feature=rng.choice(FEATURES),
                name=rng.choice(NAMES),
            )
            sentiment = str(scenario["sentiment"])
            intent = str(scenario["intent"])

        text = inject_noise(text, rng)
        rows.append(
            {
                "ticket_id": f"FB-{idx:05d}",
                "feedback_text": text,
                "sentiment": sentiment,
                "urgency_intent": intent,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    output_path = Path(__file__).resolve().parent / "customer_feedback.csv"
    df = generate_dataset(n_samples=1200, seed=SEED)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} records -> {output_path}")
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts(normalize=False).to_string())
    print("\nUrgency/Intent distribution:")
    print(df["urgency_intent"].value_counts(normalize=False).to_string())


if __name__ == "__main__":
    main()
