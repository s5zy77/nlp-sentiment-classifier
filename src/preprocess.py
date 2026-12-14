"""Custom NLP text normalization, cleaning, tokenization, lemmatization/stemming,
and stop-word filtering designed for customer feedback classification.

Implemented using pure Python standard library + Scikit-learn compatible callables so
serialized pipelines load cleanly with zero external corpus download dependencies.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterable, List, Sequence

# Domain-aware stop words: standard English filler words, while explicitly PRESERVING
# negation words ("not", "no", "never", "neither", "nor", "without", "cannot") and
# urgency/severity cues ("now", "again", "still", "down", "twice", "immediately")
# which carry crucial signal for sentiment and escalation intent.
BASE_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to", "from",
        "up", "down", "in", "out", "on", "off", "over", "under", "further",
        "once", "here", "there", "where", "why", "how", "all", "any", "both",
        "each", "few", "more", "most", "other", "some", "such", "only", "own",
        "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
        "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "am", "is",
        "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing", "would", "could", "ought",
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "as", "of",
    }
)

# Keep high-signal directional/negation words out of stop-word removal
DOMAIN_KEEP_WORDS = frozenset(
    {
        "no", "not", "nor", "never", "without", "cannot", "down", "off",
        "again", "still", "before", "after", "up", "out", "now", "why", "how",
    }
)

EFFECTIVE_STOP_WORDS = BASE_STOP_WORDS - DOMAIN_KEEP_WORDS

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",
    "'re": " are",
    "'s": " is",
    "'d": " would",
    "'ll": " will",
    "'ve": " have",
    "'m": " am",
}

IRREGULAR_LEMMAS = {
    "crashed": "crash",
    "crashing": "crash",
    "crashes": "crash",
    "charged": "charge",
    "charging": "charge",
    "charges": "charge",
    "billed": "bill",
    "billing": "bill",
    "bills": "bill",
    "canceled": "cancel",
    "cancelled": "cancel",
    "canceling": "cancel",
    "cancelling": "cancel",
    "disappeared": "disappear",
    "disappearing": "disappear",
    "failed": "fail",
    "failing": "fail",
    "fails": "fail",
    "broken": "break",
    "broke": "break",
    "breaking": "break",
    "breaks": "break",
    "loving": "love",
    "loved": "love",
    "loves": "love",
    "saving": "save",
    "saved": "save",
    "saves": "save",
    "working": "work",
    "worked": "work",
    "works": "work",
    "arriving": "arrive",
    "arrived": "arrive",
    "arrives": "arrive",
    "exporting": "export",
    "exported": "export",
    "exports": "export",
    "importing": "import",
    "imported": "import",
    "imports": "import",
    "downgraded": "downgrade",
    "upgraded": "upgrade",
    "refunds": "refund",
    "refunded": "refund",
    "outages": "outage",
    "errors": "error",
    "bugs": "bug",
    "receipts": "receipt",
    "invoices": "invoice",
    "tickets": "ticket",
    "webhooks": "webhook",
    "permissions": "permission",
    "records": "record",
}

# Pre-compiled regex patterns for fast inference
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
INVOICE_ID_RE = re.compile(r"#?(?:inv|fb)[-_]?\d+", re.IGNORECASE)
HTTP_STATUS_RE = re.compile(r"\b(4\d{2}|5\d{2})\b")
CURRENCY_RE = re.compile(r"\$\s?\d+(?:,\d{3})*(?:\.\d{2})?")
API_PATH_RE = re.compile(r"/v\d+/[a-z0-9_/-]+", re.IGNORECASE)
MULTI_PUNCT_RE = re.compile(r"([!?]){2,}")
NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s!?]")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9_]+|[!?]")


def normalize_unicode_and_case(text: str) -> str:
    """Decode HTML entities, normalize Unicode (NFKC), expand contractions, and lowercase."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).lower().strip()
    for contraction, expansion in CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    return text


def clean_text_regex(text: str) -> str:
    """Replace high-cardinality entities with semantic placeholders and strip noise."""
    text = URL_RE.sub(" __url__ ", text)
    text = EMAIL_RE.sub(" __email__ ", text)
    text = INVOICE_ID_RE.sub(" __ticket_ref__ ", text)
    text = API_PATH_RE.sub(" __api_endpoint__ ", text)
    text = CURRENCY_RE.sub(" __currency_amount__ ", text)
    # Preserve HTTP 4xx/5xx error codes as explicit diagnostic tokens
    text = HTTP_STATUS_RE.sub(r" __http_\1__ ", text)
    # Normalize repeated exclamation/question marks into explicit emphasis tokens
    text = MULTI_PUNCT_RE.sub(r" \1 __emph__ ", text)
    text = NON_ALNUM_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Regex tokenizer preserving placeholder tokens and emphatic punctuation."""
    return TOKEN_RE.findall(text)


def stem_and_lemmatize(token: str) -> str:
    """Hybrid dictionary lemmatizer + lightweight Porter-style suffix stemmer."""
    if token.startswith("__") and token.endswith("__"):
        return token
    if token in {"!", "?"}:
        return token
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]

    word = token
    if len(word) <= 3:
        return word

    # Step 1: Plurals & verb agreement
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses") and len(word) > 5:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]

    # Step 2: Past tense & progressive participles
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        word = stem
    elif word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        word = stem

    # Step 3: Adverbial / nominal suffixes
    for suffix, min_len in (("ingly", 7), ("edly", 6), ("ation", 7), ("ment", 6), ("ly", 5)):
        if word.endswith(suffix) and len(word) >= min_len:
            word = word[: -len(suffix)]
            break

    return word


def filter_stopwords(tokens: Sequence[str]) -> List[str]:
    """Remove low-signal stop words while retaining negations, placeholders, and cues."""
    cleaned: List[str] = []
    for tok in tokens:
        if tok in EFFECTIVE_STOP_WORDS:
            continue
        if len(tok) == 1 and tok not in {"!", "?"}:
            continue
        cleaned.append(tok)
    return cleaned


def preprocess_tokens(text: str) -> List[str]:
    """Full token-level preprocessing pipeline used directly by TfidfVectorizer."""
    normalized = normalize_unicode_and_case(text)
    cleaned = clean_text_regex(normalized)
    tokens = tokenize(cleaned)
    normalized_tokens = [stem_and_lemmatize(tok) for tok in tokens]
    return filter_stopwords(normalized_tokens)


def preprocess_text(text: str) -> str:
    """Return preprocessed whitespace-joined string representation."""
    return " ".join(preprocess_tokens(text))


def preprocess_corpus(texts: Iterable[str]) -> List[str]:
    """Batch-preprocess an iterable of raw feedback strings."""
    return [preprocess_text(t) for t in texts]
