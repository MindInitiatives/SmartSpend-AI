"""
tests/test_classifier_interface.py
────────────────────────────────────
Fast unit tests for the classifier interface. No real model weights needed.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from smartspend.classifier.base import Prediction, Transaction
from smartspend.classifier.composite import CompositeCategoriser
from smartspend.classifier.rules import RulesCategoriser
from smartspend.classifier.stub import StubCategoriser


# ── helpers ────────────────────────────────────────────────────────────────────

def _txn(
    desc: str,
    direction: str = "debit",
    tid: str = "t1",
    amount: str = "1000",
) -> Transaction:
    return Transaction(
        id=tid,
        date=date(2026, 10, 1),
        description=desc,
        amount=Decimal(amount),
        direction=direction,  # type: ignore[arg-type]
    )


class _FakeCategoriser:
    """Fake primary that returns a fixed prediction per call; tracks call count."""

    def __init__(self, predictions: list[Prediction]) -> None:
        self._predictions = predictions
        self.call_count = 0

    def categorise(self, transactions: list[Transaction]) -> list[Prediction]:
        self.call_count += 1
        return self._predictions[: len(transactions)]


def _fixed_pred(
    tid: str = "t1",
    category: str = "Others",
    confidence: float = 0.3,
    source: str = "distilbert",
    needs_review: bool = True,
    top_k: list | None = None,
) -> Prediction:
    return Prediction(
        transaction_id=tid,
        category=category,
        confidence=confidence,
        source=source,
        needs_review=needs_review,
        top_k=top_k or [("Others", 0.3)],
    )


# ── 1. output order preserved ─────────────────────────────────────────────────

def test_output_order_preserved():
    txns = [
        _txn("MTN AIRTIME 500", tid="a"),
        _txn("SHOPRITE LEKKI", tid="b"),
        _txn("UBER TRIP", tid="c"),
    ]
    preds = StubCategoriser().categorise(txns)
    assert len(preds) == 3
    assert [p.transaction_id for p in preds] == ["a", "b", "c"]


# ── 2. credits become Income without calling the model ────────────────────────

def test_credits_become_income_no_model_call():
    credit = _txn("SALARY CREDIT", direction="credit", tid="c1")
    debit = _txn("MTN AIRTIME", direction="debit", tid="d1")

    fake = _FakeCategoriser([_fixed_pred(tid="d1")])
    # Composite wraps the fake as primary; credits must be handled before delegation
    composite = CompositeCategoriser(fake, StubCategoriser())
    preds = composite.categorise([credit, debit])

    income_pred = preds[0]
    assert income_pred.transaction_id == "c1"
    assert income_pred.category == "Income"
    assert income_pred.confidence == 1.0
    assert income_pred.source == "direction"
    assert income_pred.needs_review is False
    assert income_pred.top_k == []


def test_credits_income_via_rules():
    credit = _txn("SALARY PAYMENT", direction="credit", tid="cr1")
    preds = RulesCategoriser().categorise([credit])
    assert preds[0].category == "Income"
    assert preds[0].source == "direction"
    assert preds[0].needs_review is False


def test_credits_income_via_stub():
    credit = _txn("DIVIDENDS", direction="credit", tid="cr2")
    preds = StubCategoriser().categorise([credit])
    assert preds[0].category == "Income"


# ── 3. rules: match and no-match ──────────────────────────────────────────────

def test_rules_match_mtn():
    preds = RulesCategoriser().categorise([_txn("MTN AIRTIME 500")])
    p = preds[0]
    assert p.category == "Airtime"
    assert p.confidence == 0.9
    assert p.source == "rules"
    assert p.needs_review is False    # 0.9 >= CONFIDENCE_THRESHOLD (0.75)


def test_rules_match_netflix():
    preds = RulesCategoriser().categorise([_txn("NETFLIX.COM")])
    p = preds[0]
    assert p.category == "Subscription"
    assert p.confidence == 0.9
    assert p.source == "rules"


def test_rules_no_match():
    preds = RulesCategoriser().categorise([_txn("NIP TRF TO JOHN DOE")])
    p = preds[0]
    assert p.category == "Others"
    assert p.confidence == 0.0
    assert p.source == "rules"
    assert p.needs_review is True


def test_rules_match_shoprite():
    preds = RulesCategoriser().categorise([_txn("POS PURCHASE SHOPRITE LEKKI")])
    p = preds[0]
    assert p.category == "Groceries"


def test_rules_match_rccg():
    preds = RulesCategoriser().categorise([_txn("RCCG TITHE MARCH")])
    p = preds[0]
    assert p.category == "Charity"


# ── 4. composite routing: all four combinations ───────────────────────────────

# Combination A: primary does NOT need review → keep primary
def test_composite_keeps_confident_primary():
    primary_pred = _fixed_pred(
        tid="t1", category="Food", confidence=0.95, needs_review=False
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    txns = [_txn("SOME UNKNOWN MERCHANT", tid="t1")]
    preds = composite.categorise(txns)

    assert preds[0].category == "Food"
    assert preds[0].source == "distilbert"
    assert preds[0].needs_review is False


# Combination B: primary needs review AND fallback matched → rules_fallback
def test_composite_falls_back_when_primary_uncertain_and_rule_matches():
    primary_pred = _fixed_pred(
        tid="t1", category="Others", confidence=0.3, needs_review=True
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    # "NETFLIX.COM" will match the Subscription rule
    txns = [_txn("NETFLIX.COM", tid="t1")]
    preds = composite.categorise(txns)

    assert preds[0].category == "Subscription"
    assert preds[0].source == "rules_fallback"
    assert preds[0].needs_review is False   # RULE_CONFIDENCE (0.9) >= threshold


# Combination C: primary needs review AND fallback did NOT match → keep primary
def test_composite_keeps_primary_when_fallback_no_match():
    primary_pred = _fixed_pred(
        tid="t1", category="Others", confidence=0.3, needs_review=True
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    # No keyword will match "NIP TRF TO JOHN DOE"
    txns = [_txn("NIP TRF TO JOHN DOE", tid="t1")]
    preds = composite.categorise(txns)

    assert preds[0].source == "distilbert"
    assert preds[0].needs_review is True


# Combination D: credit → Income in both primary and fallback → composite keeps Income
def test_composite_credit_always_income():
    primary_pred = Prediction(
        transaction_id="c1",
        category="Income",
        confidence=1.0,
        source="direction",
        needs_review=False,
        top_k=[],
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    txns = [_txn("SALARY CREDIT", direction="credit", tid="c1")]
    preds = composite.categorise(txns)

    assert preds[0].category == "Income"
    assert preds[0].needs_review is False


# ── 5. get_categoriser factory ────────────────────────────────────────────────

def test_get_categoriser_stub():
    from smartspend.classifier import get_categoriser
    c = get_categoriser("stub")
    assert isinstance(c, StubCategoriser)


def test_get_categoriser_rules():
    from smartspend.classifier import get_categoriser
    c = get_categoriser("rules")
    assert isinstance(c, RulesCategoriser)


def test_get_categoriser_unknown_raises():
    from smartspend.classifier import get_categoriser
    with pytest.raises(ValueError, match="Unknown categoriser"):
        get_categoriser("banana")


def test_get_categoriser_env_var(monkeypatch):
    from smartspend.classifier import get_categoriser
    monkeypatch.setenv("SMARTSPEND_CATEGORISER", "stub")
    c = get_categoriser()
    assert isinstance(c, StubCategoriser)


# ── 6. word-boundary false-positive prevention ────────────────────────────────

def test_global_accelerex_does_not_match_airtime():
    # "glo" is a substring of "global" — must NOT fire with word-boundary rules.
    preds = RulesCategoriser().categorise([_txn("GLOBAL ACCELEREX POS")])
    p = preds[0]
    assert p.category != "Airtime", (
        f"'global' should not match keyword 'glo'; got category={p.category}"
    )
    assert p.category == "Others"


def test_sparkle_lounge_does_not_match_groceries():
    # "spar" is a substring of "sparkle" — must NOT fire with word-boundary rules.
    preds = RulesCategoriser().categorise([_txn("SPARKLE LOUNGE LEKKI")])
    p = preds[0]
    assert p.category != "Groceries", (
        f"'sparkle' should not match keyword 'spar'; got category={p.category}"
    )
    assert p.category == "Others"


def test_mtn_airtime_still_matches():
    preds = RulesCategoriser().categorise([_txn("MTN AIRTIME 08031234567")])
    assert preds[0].category == "Airtime"


def test_total_energies_still_matches_transport():
    preds = RulesCategoriser().categorise([_txn("TOTAL ENERGIES IKOYI")])
    assert preds[0].category == "Transport"


# ── 7. composite disagreement flagging ───────────────────────────────────────

def test_composite_flags_disagreement():
    # Confident primary says "Food"; rules say "Transport" (via "uber").
    primary_pred = _fixed_pred(
        tid="t1", category="Food", confidence=0.92, needs_review=False
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    txns = [_txn("UBER TRIP LEKKI", tid="t1")]
    preds = composite.categorise(txns)

    p = preds[0]
    assert p.category == "Food"          # primary category kept
    assert p.source == "disagreement"
    assert p.needs_review is True
    assert p.rule_category == "Transport"


def test_composite_no_disagreement_when_rules_agree():
    # Confident primary says "Airtime"; rules also match "Airtime".
    primary_pred = _fixed_pred(
        tid="t1", category="Airtime", confidence=0.95, needs_review=False
    )
    fake_primary = _FakeCategoriser([primary_pred])
    composite = CompositeCategoriser(fake_primary, RulesCategoriser())

    txns = [_txn("MTN AIRTIME 08031234567", tid="t1")]
    preds = composite.categorise(txns)

    p = preds[0]
    assert p.source != "disagreement"
    assert p.needs_review is False
    assert p.rule_category is None
