"""
smartspend/classifier/base.py
─────────────────────────────
Core data types and the Categoriser protocol.

"Income" is returned for credit transactions without calling any model.
It sits outside the 13 trained spending categories and must not be
passed to downstream spending-analysis code as a category to predict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal, Protocol


@dataclass
class Transaction:
    """A single bank transaction ready for classification."""

    id: str
    date: date
    description: str            # raw narration string from the bank
    amount: Decimal             # positive value; direction carries the sign semantics
    direction: Literal["debit", "credit"]
    merchant: str | None = None
    balance: Decimal | None = None  # running balance from statement, when available


@dataclass
class Prediction:
    """Classification result for one transaction."""

    transaction_id: str
    category: str              # one of the 13 trained categories, or "Income"
    confidence: float          # 0.0–1.0
    source: str                # "distilbert" | "rules" | "rules_fallback" | "disagreement" | "direction"
    needs_review: bool         # True when confidence < CONFIDENCE_THRESHOLD
    top_k: list[tuple[str, float]]   # top-3 (category, probability) pairs; empty for credits
    rule_category: str | None = None  # set by composite when model and rules disagree


class Categoriser(Protocol):
    """Interface every categoriser must satisfy.

    Output order must match input order exactly.
    Credit transactions must be returned as category "Income",
    source "direction", confidence 1.0, needs_review False, top_k [].
    """

    def categorise(self, transactions: list[Transaction]) -> list[Prediction]:
        ...
