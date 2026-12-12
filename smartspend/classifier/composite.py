"""
smartspend/classifier/composite.py
────────────────────────────────────
Composite categoriser: uses a primary (ML) prediction, falls back to
rules when the primary is uncertain, and flags disagreement when a
confident primary and the rules point to different categories.

Credits are pre-screened and returned as Income before either model is
called, so neither the primary nor the fallback ever sees a credit.
"""

from __future__ import annotations

from src.config import CONFIDENCE_THRESHOLD
from smartspend.classifier.base import Categoriser, Prediction, Transaction


class CompositeCategoriser:
    """
    Routing logic (debits only; credits always return Income):

    1. Primary confident, rules agree or no rule → keep primary unchanged.
    2. Primary confident, rules matched a DIFFERENT category → keep primary
       category but set source="disagreement", needs_review=True, and record
       the rule's category in Prediction.rule_category for human inspection.
    3. Primary uncertain (needs_review=True) and rules matched → return the
       rule prediction with source="rules_fallback".
    4. Primary uncertain and rules did not match → keep primary, still flagged.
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

            rule_matched = fallback.rule_category is not None

            if not primary.needs_review and rule_matched and fallback.category != primary.category:
                # Case 2: confident primary but rules disagree — flag for review.
                result[txn_idx] = Prediction(
                    transaction_id=primary.transaction_id,
                    category=primary.category,
                    confidence=primary.confidence,
                    source="disagreement",
                    needs_review=True,
                    top_k=primary.top_k,
                    rule_category=fallback.category,
                )
            elif primary.needs_review and rule_matched:
                # Case 3: uncertain primary, rules matched — use the rule.
                result[txn_idx] = Prediction(
                    transaction_id=fallback.transaction_id,
                    category=fallback.category,
                    confidence=fallback.confidence,
                    source="rules_fallback",
                    needs_review=fallback.confidence < CONFIDENCE_THRESHOLD,
                    top_k=fallback.top_k,
                )
            else:
                # Cases 1 and 4: keep primary as-is.
                result[txn_idx] = primary

        return result  # type: ignore[return-value]
