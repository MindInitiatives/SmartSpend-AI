"""
tests/test_analysis.py
──────────────────────
Truth-based tests for the analysis layer.  All tests use
build_frame_from_truth() so they are independent of the classifier.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from smartspend.analysis.frame import normalise_merchant, build_frame_from_truth
from smartspend.analysis.spending import (
    spending_summary,
    income_summary,
    monthly_totals,
    top_merchants,
    compare_periods,
)
from smartspend.analysis.recurring import find_recurring

_EVALS = Path(__file__).resolve().parent.parent / "evals" / "statements"
_SAMPLE_A_CSV = _EVALS / "sample_a_ng_bank_style.csv"
_SAMPLE_A_TRUTH = _EVALS / "sample_a_ng_bank_style.truth.json"
_SAMPLE_B_CSV = _EVALS / "sample_b_generic_signed.csv"
_SAMPLE_B_TRUTH = _EVALS / "sample_b_generic_signed.truth.json"


# ── normalise_merchant table ────────────────────────────────────────────────

MERCHANT_TABLE = [
    # (narration, expected_key)
    ("NETFLIX SUBSCRIPTION MONTHLY",             "netflix"),
    ("NETFLIX SUBSCRIPTION MONTHLY",             "netflix"),          # duplicate → same key
    ("UBER TRIP VI FT0433218196",                "uber"),
    ("UBER TRIP IKEJA FT4835030564",             "uber"),             # different location → same key
    ("BOLT TRIP VI FT8637940265",                "bolt"),
    ("DSTV PREMIUM SUBSCRIPTION",               "dstv"),
    ("DSTV PREMIUM SUBSCRIPTION",               "dstv"),             # duplicate → same key
    ("SPOTIFY PREMIUM MONTHLY",                 "spotify"),
    ("POS PURCHASE SHOPRITE LEKKI POS2824",     "shoprite"),
    ("MAMA CASS IKOYI POS5741",                 "mama cass"),
    ("MTN AIRTIME 08030133890",                 "mtn airtime"),
    ("MEDPLUS PHARMACY LEKKI",                  "medplus pharmacy"),
    ("CHICKEN REPUBLIC VICTORIA ISLAND POS4257","chicken republic"),
    ("TOTAL ENERGIES IKOYI",                    "total energies"),
    ("RCCG TITHE",                              "rccg tithe"),
    ("APPLE MUSIC MONTHLY",                     "apple music"),
    ("AIRTEL DATA VTU 08139593103",             "airtel data vtu"),
    ("EKEDC PREPAID METER 1234567890",          "ekedc prepaid meter"),
]


def test_normalise_merchant_table():
    for narration, expected in MERCHANT_TABLE:
        result = normalise_merchant(narration)
        assert result == expected, (
            f"normalise_merchant({narration!r}) = {result!r}, expected {expected!r}"
        )


def test_all_netflix_rows_same_key():
    keys = {normalise_merchant(n) for n, _ in MERCHANT_TABLE if "NETFLIX" in n}
    assert keys == {"netflix"}


def test_all_uber_rows_same_key():
    keys = {normalise_merchant(n) for n, _ in MERCHANT_TABLE if "UBER" in n}
    assert keys == {"uber"}


def test_all_dstv_rows_same_key():
    keys = {normalise_merchant(n) for n, _ in MERCHANT_TABLE if "DSTV" in n}
    assert keys == {"dstv"}


# ── fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def df_a():
    return build_frame_from_truth(str(_SAMPLE_A_CSV), str(_SAMPLE_A_TRUTH))


@pytest.fixture(scope="module")
def df_b():
    return build_frame_from_truth(str(_SAMPLE_B_CSV), str(_SAMPLE_B_TRUTH))


# ── find_recurring – sample_a ───────────────────────────────────────────────

def test_find_recurring_sample_a_planted_subscriptions(df_a):
    """Netflix, Spotify and DSTV must each be detected with monthly cadence."""
    rec = find_recurring(df_a)
    detected_keys = {r["merchant_key"] for r in rec}

    missing = []
    for merchant_key in ("netflix", "spotify", "dstv"):
        if merchant_key not in detected_keys:
            missing.append(merchant_key)

    extras = detected_keys - {"netflix", "spotify", "dstv"}
    if extras:
        # Print extra detections but do not fail on them.
        print(f"\nExtra recurring detections in sample_a: {sorted(extras)}")

    assert not missing, f"Planted subscriptions not detected: {missing}"

    for r in rec:
        if r["merchant_key"] in ("netflix", "spotify", "dstv"):
            assert r["cadence"] == "monthly", (
                f"{r['merchant_key']} cadence: expected 'monthly', got {r['cadence']!r}"
            )
            assert r["occurrences"] == 3
            assert r["status"] == "confirmed"


def test_find_recurring_sample_a_typical_amounts(df_a):
    """Planted amounts: Netflix 4500, Spotify 2000, DSTV 24500."""
    rec = {r["merchant_key"]: r for r in find_recurring(df_a)}
    assert rec["netflix"]["typical_amount"] == "4500.00"
    assert rec["spotify"]["typical_amount"] == "2000.00"
    assert rec["dstv"]["typical_amount"] == "24500.00"


# ── find_recurring – sample_b ───────────────────────────────────────────────

def test_find_recurring_sample_b_planted_subscriptions(df_b):
    """Showmax, Apple Music, Canva Pro and IPNX must each be detected."""
    rec = find_recurring(df_b)
    detected_keys = {r["merchant_key"] for r in rec}

    # Planted merchant keys after normalisation
    expected = {"showmax", "apple music", "canva pro", "ipnx internet"}
    missing = expected - detected_keys
    extras = detected_keys - expected
    if extras:
        print(f"\nExtra recurring detections in sample_b: {sorted(extras)}")

    assert not missing, f"Planted subscriptions not detected: {missing}"

    for r in rec:
        if r["merchant_key"] in expected:
            assert r["cadence"] == "monthly"
            assert r["status"] == "possible"  # exactly 2 occurrences


# ── compare_periods sample_a: October vs November ───────────────────────────

def test_compare_periods_nov_causes(df_a):
    """Health and Food must increase Oct→Nov; hospital bill drives the Health spike.

    Note: the truth.json November increase cause for Transport is stated as
    'vs September', not vs October, so only Health and Food are asserted here.
    """
    result = compare_periods(df_a, "2026-10", "2026-11")

    increased = [
        r["category"] for r in result["categories"]
        if Decimal(r["abs_change"]) > 0
    ]
    for expected_cat in ("Health", "Food"):
        assert expected_cat in increased, (
            f"Expected {expected_cat} to be increased Oct→Nov. "
            f"Increased categories: {increased}"
        )


def test_compare_periods_hospital_in_top5(df_a):
    """The 82500 Reddington Hospital debit must appear in largest_b_transactions."""
    result = compare_periods(df_a, "2026-10", "2026-11")
    top5_amounts = [r["amount"] for r in result["largest_b_transactions_in_increased_categories"]]
    assert "82500.00" in top5_amounts, (
        f"Hospital bill (82500) not in top5: {top5_amounts}"
    )


# ── hand-check September spending_summary ───────────────────────────────────

def test_spending_summary_sept_matches_sum(df_a):
    """spending_summary for 2026-09 must equal the independent sum of debit amounts."""
    expected_total = sum(
        row["amount"]
        for _, row in df_a.iterrows()
        if row["direction"] == "debit" and row["month"] == "2026-09"
    )

    result = spending_summary(df_a, start="2026-09", end="2026-09")
    assert Decimal(result["total_spend"]) == Decimal(str(expected_total)).quantize(
        Decimal("0.01"), rounding=__import__("decimal").ROUND_HALF_UP
    )


# ── edge cases ───────────────────────────────────────────────────────────────

def test_spending_summary_empty_period(df_a):
    result = spending_summary(df_a, start="2030-01", end="2030-01")
    assert result["total_spend"] == "0.00"
    assert result["rows"] == []
    assert result["needs_review_count"] == 0


def test_spending_summary_credits_only_period(df_a):
    """A period where all matching rows are credits must return zero spend."""
    credits_only = df_a[df_a["direction"] == "credit"].copy()
    result = spending_summary(credits_only)
    assert result["total_spend"] == "0.00"
    assert result["rows"] == []


def test_spending_summary_single_transaction(df_a):
    single = df_a[df_a["direction"] == "debit"].head(1).copy()
    result = spending_summary(single)
    assert len(result["rows"]) == 1
    assert result["rows"][0]["count"] == 1
    assert Decimal(result["total_spend"]) > 0


def test_compare_periods_pct_change_zero_a(df_a):
    """pct_change must be None when period_a has no debits."""
    empty = df_a.copy()
    # Create a fake a period that has no rows
    result = compare_periods(empty, "2030-01", "2026-11")
    assert result["pct_change"] is None
    assert result["a_total"] == "0.00"


# ── monthly_totals ───────────────────────────────────────────────────────────

def test_monthly_totals_has_all_months(df_a):
    totals = monthly_totals(df_a)
    months = {r["month"] for r in totals}
    assert {"2026-09", "2026-10", "2026-11"}.issubset(months)


def test_monthly_totals_nov_spend_exceeds_oct(df_a):
    """Nov total (325,400.00) > Oct total (275,600.00) per truth.json november_vs_october."""
    totals = {r["month"]: r for r in monthly_totals(df_a)}
    assert Decimal(totals["2026-11"]["spend"]) > Decimal(totals["2026-10"]["spend"]), (
        f"Expected Nov spend > Oct spend, got "
        f"Nov={totals['2026-11']['spend']} Oct={totals['2026-10']['spend']}"
    )


def test_monthly_totals_net(df_a):
    totals = {r["month"]: r for r in monthly_totals(df_a)}
    for month, row in totals.items():
        expected_net = Decimal(row["income"]) - Decimal(row["spend"])
        assert Decimal(row["net"]) == expected_net, f"Net mismatch in {month}"


# ── income_summary ───────────────────────────────────────────────────────────

def test_income_summary_refund_split(df_a):
    result = income_summary(df_a, "2026-09", "2026-11")
    # sample_a has at least one REFUND row (row 17 and row 54)
    assert result["refund_count"] >= 1
    # Total credits = refunds + other income
    total = Decimal(result["refund_total"]) + Decimal(result["other_income_total"])
    assert total == Decimal(result["total_credits"])
