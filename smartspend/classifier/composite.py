"""
smartspend/classifier/composite.py
────────────────────────────────────
Composite categoriser: uses a primary (ML) prediction and falls back to
a rules-based prediction when the primary is uncertain.

Credits are pre-screened and returned as Income before either model is
called, so neither the primary nor the fallback ever sees a credit.
"""

from __future__ import annotations

from src.config import CONFIDENCE_THRESHOLD
from smartspend.classifier.base import Categoriser, Prediction, Transaction


class CompositeCategoriser:
    """
    Routing logic:

    1. Credits are returned as Income (source "direction") without calling
       either the primary or the fallback.
    2. For debits, the primary is called first.
       - primary.needs_review is False → keep the primary prediction.
       - primary.needs_review is True AND fallback matched a rule
         (fallback.confidence > 0.0) → return the fallback with
         source="rules_fallback"; needs_review is re-evaluated against
         CONFIDENCE_THRESHOLD.
       - primary.needs_review is True AND fallback did not match
         (fallback.confidence == 0.0) → keep the primary, still flagged
         for review.
    """

    def __init__(self, primary: Categoriser, fallback: Categoriser) -> None:
        self._primary = primary
        self._fallback = fallback

    def categorise(self, transactions: list[Transaction]) -> list[Prediction]:
        result: list[Prediction | None] = [None] * len(transactions)

        # Pre-screen credits — neither model sees them
        debit_indices: list[int] = []
        for i, t in enumerate(transactions):
            if t.direction == "credit":
                result[i] = Prediction(
                    transaction_id=t.id,
                    category="Income",
                    confidence=1.0,
                    source="direction",
                    needs_review=False,
                    top_k=[],
                )
            else:
                debit_indices.append(i)

        if not debit_indices:
            return result  # type: ignore[return-value]

        debit_txns = [transactions[i] for i in debit_indices]
        primary_preds = self._primary.categorise(debit_txns)
        fallback_preds = self._fallback.categorise(debit_txns)

        for list_pos, txn_idx in enumerate(debit_indices):
            primary = primary_preds[list_pos]
            fallback = fallback_preds[list_pos]

            if primary.needs_review and fallback.confidence > 0.0:
                result[txn_idx] = Prediction(
                    transaction_id=fallback.transaction_id,
                    category=fallback.category,
                    confidence=fallback.confidence,
                    source="rules_fallback",
                    needs_review=fallback.confidence < CONFIDENCE_THRESHOLD,
                    top_k=fallback.top_k,
                )
            else:
                result[txn_idx] = primary

        return result  # type: ignore[return-value]
