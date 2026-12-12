"""
tests/test_store.py
────────────────────
Fast unit tests for the SQLite store.  Uses tmp_path so the real
var/smartspend.db is never touched.
"""

from __future__ import annotations

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from smartspend.classifier.base import Prediction, Transaction
from smartspend.store.db import SmartSpendStore

EVALS = Path(__file__).parent.parent / "evals" / "statements"


def _store(tmp_path: Path) -> SmartSpendStore:
    return SmartSpendStore(path=tmp_path / "test.db")


def _pred(txn_id: str, category: str = "Food", confidence: float = 0.9,
          needs_review: bool = False) -> Prediction:
    return Prediction(
        transaction_id=txn_id,
        category=category,
        confidence=confidence,
        source="distilbert",
        needs_review=needs_review,
        top_k=[(category, confidence)],
    )


# ── load_statement ────────────────────────────────────────────────────────────

def test_load_statement_returns_id(tmp_path):
    store = _store(tmp_path)
    stmt_id = store.load_statement(str(EVALS / "sample_b_generic_signed.csv"))
    assert isinstance(stmt_id, str) and len(stmt_id) > 0


def test_load_statement_idempotent(tmp_path):
    store = _store(tmp_path)
    path = str(EVALS / "sample_b_generic_signed.csv")
    id1 = store.load_statement(path)
    id2 = store.load_statement(path)
    assert id1 == id2


def test_idempotent_no_duplicate_rows(tmp_path):
    store = _store(tmp_path)
    path = str(EVALS / "sample_b_generic_signed.csv")
    store.load_statement(path)
    store.load_statement(path)
    count = store._conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    assert count == 41  # sample_b has 41 rows


def test_load_explicit_format(tmp_path):
    store = _store(tmp_path)
    stmt_id = store.load_statement(
        str(EVALS / "sample_a_ng_bank_style.csv"),
        bank_format="ng_bank_style",
    )
    assert stmt_id


# ── predictions ───────────────────────────────────────────────────────────────

def test_add_prediction(tmp_path):
    store = _store(tmp_path)
    store.load_statement(str(EVALS / "sample_b_generic_signed.csv"))
    txn_id = store._conn.execute(
        "SELECT id FROM transactions LIMIT 1"
    ).fetchone()["id"]
    store.add_prediction(_pred(txn_id, "Groceries"), model_name="distilbert")
    row = store._conn.execute(
        "SELECT category FROM predictions WHERE transaction_id = ?", (txn_id,)
    ).fetchone()
    assert row["category"] == "Groceries"


# ── corrections ───────────────────────────────────────────────────────────────

def test_correction_overrides_prediction(tmp_path):
    store = _store(tmp_path)
    store.load_statement(str(EVALS / "sample_b_generic_signed.csv"))
    txn_id = store._conn.execute(
        "SELECT id FROM transactions LIMIT 1"
    ).fetchone()["id"]
    store.add_prediction(_pred(txn_id, "Food"), model_name="distilbert")
    store.add_correction(txn_id, original_category="Food", corrected_category="Groceries")

    rows = store._conn.execute(
        "SELECT category, source FROM effective_categories WHERE transaction_id = ?",
        (txn_id,),
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["category"] == "Groceries"
    assert rows[0]["source"] == "correction"


def test_prediction_returned_without_correction(tmp_path):
    store = _store(tmp_path)
    store.load_statement(str(EVALS / "sample_b_generic_signed.csv"))
    txn_id = store._conn.execute(
        "SELECT id FROM transactions LIMIT 1"
    ).fetchone()["id"]
    store.add_prediction(_pred(txn_id, "Transport"), model_name="distilbert")

    rows = store._conn.execute(
        "SELECT category, source FROM effective_categories WHERE transaction_id = ?",
        (txn_id,),
    ).fetchall()
    assert rows[0]["category"] == "Transport"
    assert rows[0]["source"] == "distilbert"


# ── export_corrections ────────────────────────────────────────────────────────

def test_export_corrections_columns(tmp_path):
    store = _store(tmp_path)
    store.load_statement(str(EVALS / "sample_b_generic_signed.csv"))
    txn_id = store._conn.execute(
        "SELECT id FROM transactions LIMIT 1"
    ).fetchone()["id"]
    store.add_prediction(_pred(txn_id, "Food"), model_name="distilbert")
    store.add_correction(txn_id, "Food", "Groceries", note="test correction")

    out = tmp_path / "corrections.csv"
    n = store.export_corrections(str(out))
    assert n == 1

    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    r = rows[0]
    assert set(r.keys()) == {
        "cleaned_text", "raw_description",
        "original_category", "corrected_category", "corrected_at",
    }
    assert r["original_category"] == "Food"
    assert r["corrected_category"] == "Groceries"
    assert r["raw_description"]     # non-empty
    assert r["cleaned_text"]        # non-empty
    # Amounts and balances must NOT appear
    assert "amount" not in r
    assert "balance" not in r


def test_export_no_amounts_or_balances(tmp_path):
    store = _store(tmp_path)
    store.load_statement(str(EVALS / "sample_a_ng_bank_style.csv"))
    txn_id = store._conn.execute(
        "SELECT id FROM transactions LIMIT 1"
    ).fetchone()["id"]
    store.add_prediction(_pred(txn_id, "Bills"), model_name="distilbert")
    store.add_correction(txn_id, "Bills", "Subscription")

    out = tmp_path / "corr.csv"
    store.export_corrections(str(out))
    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            keys_lower = {k.lower() for k in row.keys()}
            assert "amount" not in keys_lower
            assert "balance" not in keys_lower
