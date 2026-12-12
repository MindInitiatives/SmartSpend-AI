"""
smartspend/classifier/rules.py
───────────────────────────────
Keyword-rule categoriser. No model weights required.

Keywords are matched on word boundaries (\\b...\\b, case-insensitive)
built from MERCHANT_KEYWORD_RULES in label_mapper. This prevents
false positives such as "glo" matching "global" or "spar" matching
"sparkle". label_mapper itself is not modified; we only import its
data and compile it into more precise patterns here.
"""

from __future__ import annotations

import re

from src.config import CONFIDENCE_THRESHOLD, RULE_CONFIDENCE
from src.utils.label_mapper import MERCHANT_KEYWORD_RULES
from src.utils.text_cleaner import clean_text
from smartspend.classifier.base import Prediction, Transaction

# Compiled once at import time — one pattern per keyword group.
_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r'\b(?:' + '|'.join(re.escape(kw) for kw in keywords) + r')\b',
            re.IGNORECASE,
        ),
        category,
    )
    for keywords, category in MERCHANT_KEYWORD_RULES
]


def _match_category(text: str) -> str | None:
    for pattern, category in _RULES:
        if pattern.search(text):
            return category
    return None


class RulesCategoriser:
    """Categorises by word-boundary keyword matching on cleaned text. No ML model needed."""

    def categorise(self, transactions: list[Transaction]) -> list[Prediction]:
        predictions: list[Prediction] = []

        for t in transactions:
            if t.direction == "credit":
                predictions.append(
                    Prediction(
                        transaction_id=t.id,
                        category="Income",
                        confidence=1.0,
                        source="direction",
                        needs_review=False,
                        top_k=[],
                    )
                )
                continue

            cleaned = clean_text(t.description)
            category = _match_category(cleaned)

            if category is not None:
                predictions.append(
                    Prediction(
                        transaction_id=t.id,
                        category=category,
                        confidence=RULE_CONFIDENCE,
                        source="rules",
                        needs_review=RULE_CONFIDENCE < CONFIDENCE_THRESHOLD,
                        top_k=[(category, RULE_CONFIDENCE)],
                        rule_category=category,  # signals that a rule fired
                    )
                )
            else:
                predictions.append(
                    Prediction(
                        transaction_id=t.id,
                        category="Others",
                        confidence=0.0,
                        source="rules",
                        needs_review=True,
                        top_k=[],
                    )
                )

        return predictions
