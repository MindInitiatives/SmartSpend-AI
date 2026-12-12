"""
smartspend/analysis/frame.py
─────────────────────────────
Build analysis DataFrames from the store or from truth files (for
evaluation independent of the classifier).
"""

from __future__ import annotations

import csv as _csv
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from smartspend.statements.registry import get_parser
from src.utils.text_cleaner import clean_text

# Tokens stripped when normalising merchant names (applied after clean_text).
_GENERIC = frozenset({
    "trip", "purchase", "payment", "subscription", "monthly", "premium",
    "transfer", "credit", "debit", "renewal", "recharge", "account",
})
_PREFIXES = frozenset({
    "pos", "nip", "web", "ft", "trf", "neft", "rtgs", "ussd", "mob",
    "to", "from",
})
_LOCATIONS = frozenset({
    "vi", "ikeja", "lekki", "surulere", "ajah", "ikoyi", "victoria",
    "island", "phase", "estate", "avenue", "close", "road", "street",
    "mall", "plaza", "centre", "center", "terminal", "park",
})
_DROP = _GENERIC | _PREFIXES | _LOCATIONS

# Column name aliases for group_by parameter
_GROUP_COL: dict[str, str] = {
    "category": "category",
    "merchant": "merchant_key",
    "month": "month",
}


def normalise_merchant(description: str) -> str:
    """Reduce a narration to a stable merchant key.

    1. Apply clean_text (strips bank noise, long numbers, known city names).
    2. Drop any token containing a digit.
    3. Drop prefix tokens (pos, nip, web, ft, trf …).
    4. Drop generic words (trip, purchase, payment, subscription, monthly …).
    5. Drop Nigerian location words (vi, ikeja, lekki, ikoyi …).
    6. Return remaining tokens joined with a single space.
    """
    cleaned = clean_text(description)
    tokens = []
    for tok in cleaned.split():
        if any(ch.isdigit() for ch in tok):
            continue
        if tok.lower() in _DROP:
            continue
        tokens.append(tok.lower())
    return " ".join(tokens) if tokens else cleaned.lower().strip()


def build_frame(store, statement_id: str) -> pd.DataFrame:
    """Build an analysis DataFrame for one statement from the store.

    Columns: id, date, month, description, merchant_key, amount (Decimal),
    direction, category (effective: correction else prediction), confidence,
    source, needs_review.
    """
    rows = store._conn.execute(
        """
        SELECT t.id, t.date, t.description, t.amount, t.direction,
               ec.category, ec.source,
               p.confidence, p.needs_review
        FROM transactions t
        JOIN effective_categories ec ON t.id = ec.transaction_id
        LEFT JOIN predictions p ON t.id = p.transaction_id
        WHERE t.statement_id = ?
        ORDER BY t.date, t.row_number
        """,
        (statement_id,),
    ).fetchall()

    records = []
    for r in rows:
        amt = Decimal(r["amount"])
        records.append({
            "id": r["id"],
            "date": r["date"],
            "month": r["date"][:7],
            "description": r["description"],
            "merchant_key": normalise_merchant(r["description"]),
            "amount": amt,
            "direction": r["direction"],
            "category": r["category"],
            "confidence": r["confidence"],
            "source": r["source"],
            "needs_review": bool(r["needs_review"]) if r["needs_review"] is not None else False,
        })

    return pd.DataFrame(records)


def build_frame_from_truth(statement_csv: str, truth_json: str) -> pd.DataFrame:
    """Build an analysis DataFrame using planted truth categories.

    Uses the same column layout as build_frame but sets confidence=1.0 and
    source='truth'.  Intended for tests and evaluation that must be independent
    of the classifier.
    """
    csv_path = Path(statement_csv)
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        header = [h.strip() for h in next(_csv.reader(fh))]
    parser = get_parser(header)
    result = parser.parse(str(csv_path))

    with open(truth_json, encoding="utf-8") as fh:
        truth = json.load(fh)
    true_cats: dict[str, str] = truth["true_category"]

    records = []
    for pr in result.parsed_rows:
        t = pr.transaction
        category = true_cats.get(str(pr.row_number), "Others")
        records.append({
            "id": t.id,
            "date": str(t.date),
            "month": str(t.date)[:7],
            "description": t.description,
            "merchant_key": normalise_merchant(t.description),
            "amount": t.amount,
            "direction": t.direction,
            "category": category,
            "confidence": 1.0,
            "source": "truth",
            "needs_review": False,
        })

    return pd.DataFrame(records)
