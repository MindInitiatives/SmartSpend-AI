"""
scripts/spot_check.py
─────────────────────
Runs distilbert, rules and composite categorisers on 10 sample narrations
and prints a comparison table, including wall-clock time for the DistilBERT
batch.

Usage:
  python -m scripts.spot_check
  # or
  PYTHONPATH=. python scripts/spot_check.py
"""

from __future__ import annotations

import sys
import time
from datetime import date
from decimal import Decimal

# Ensure repo root is on the path when run directly
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.text_cleaner import clean_text
from smartspend.classifier.base import Transaction
from smartspend.classifier.distilbert import DistilBertCategoriser
from smartspend.classifier.rules import RulesCategoriser
from smartspend.classifier.composite import CompositeCategoriser

NARRATIONS = [
    "POS PURCHASE SHOPRITE LEKKI LAGOS NG",
    "NIP TRF TO JOHN DOE 0803123456 FT2309112233",
    "MTN AIRTIME 08031234567",
    "TOTAL ENERGIES IKOYI",
    "UBER *TRIP HELP.UBER.COM",
    "NETFLIX.COM",
    "RCCG TITHE",
    "Transfer to Mama upkeep",
    "DSTV SUBSCRIPTION PREMIUM",
    "CHICKEN REPUBLIC VI",
]


def _make_transactions() -> list[Transaction]:
    return [
        Transaction(
            id=str(i),
            date=date(2026, 10, 1),
            description=narration,
            amount=Decimal("1000"),
            direction="debit",
        )
        for i, narration in enumerate(NARRATIONS)
    ]


def _print_table(
    title: str,
    transactions: list[Transaction],
    preds: list,
) -> None:
    col_raw   = 42
    col_clean = 32
    col_cat   = 16
    col_conf  = 8
    col_src   = 16
    col_rev   = 7

    sep = "─" * (col_raw + col_clean + col_cat + col_conf + col_src + col_rev + 15)
    print(f"\n{title}")
    print(sep)
    header = (
        f"{'Raw':<{col_raw}}  "
        f"{'Cleaned':<{col_clean}}  "
        f"{'Category':<{col_cat}}  "
        f"{'Conf':>{col_conf}}  "
        f"{'Source':<{col_src}}  "
        f"{'Review':<{col_rev}}"
    )
    print(header)
    print(sep)
    for t, p in zip(transactions, preds):
        cleaned = clean_text(t.description)
        print(
            f"{t.description[:col_raw]:<{col_raw}}  "
            f"{cleaned[:col_clean]:<{col_clean}}  "
            f"{p.category:<{col_cat}}  "
            f"{p.confidence:>{col_conf}.4f}  "
            f"{p.source:<{col_src}}  "
            f"{'yes' if p.needs_review else 'no':<{col_rev}}"
        )
    print(sep)


def main() -> None:
    txns = _make_transactions()

    # ── DistilBERT ─────────────────────────────────────────────────────────────
    print("\nLoading DistilBERT categoriser…")
    distilbert = DistilBertCategoriser()
    distilbert._load()   # explicit warm-up so timing below is inference only

    t0 = time.perf_counter()
    db_preds = distilbert.categorise(txns)
    elapsed_ms = (time.perf_counter() - t0) * 1_000

    _print_table(
        f"DistilBERT  (batch of {len(txns)}, wall-clock {elapsed_ms:.1f} ms)",
        txns,
        db_preds,
    )

    # ── Rules ──────────────────────────────────────────────────────────────────
    rules_preds = RulesCategoriser().categorise(txns)
    _print_table("Rules", txns, rules_preds)

    # ── Composite ─────────────────────────────────────────────────────────────
    composite_preds = CompositeCategoriser(
        DistilBertCategoriser(), RulesCategoriser()
    ).categorise(txns)
    _print_table("Composite (DistilBERT primary + rules fallback)", txns, composite_preds)

    print(f"\nDistilBERT batch timing: {elapsed_ms:.1f} ms for {len(txns)} transactions "
          f"({elapsed_ms / len(txns):.1f} ms per transaction)")


if __name__ == "__main__":
    main()
