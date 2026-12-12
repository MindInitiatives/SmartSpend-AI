"""
smartspend/classifier/rules.py
───────────────────────────────
Keyword-rule categoriser. No model weights required.
"""

from __future__ import annotations

from src.config import CONFIDENCE_THRESHOLD, RULE_CONFIDENCE
from src.utils.label_mapper import merchant_to_category
from src.utils.text_cleaner import clean_text
from smartspend.classifier.base import Categoriser, Prediction, Transaction


class RulesCategoriser:
    """Categorises by keyword matching on cleaned text. No ML model needed."""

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
            category = merchant_to_category(cleaned)

            if category is not None:
                predictions.append(
                    Prediction(
                        transaction_id=t.id,
                        category=category,
                        confidence=RULE_CONFIDENCE,
                        source="rules",
                        needs_review=RULE_CONFIDENCE < CONFIDENCE_THRESHOLD,
                        top_k=[(category, RULE_CONFIDENCE)],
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
