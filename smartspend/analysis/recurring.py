"""
smartspend/analysis/recurring.py
──────────────────────────────────
Detect recurring payments from an analysis DataFrame.
"""

from __future__ import annotations

import statistics
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

_ZERO = Decimal("0")
_CENT = Decimal("0.01")


def _q(d: Decimal) -> Decimal:
    return d.quantize(_CENT, rounding=ROUND_HALF_UP)


def find_recurring(
    df: pd.DataFrame,
    min_occurrences: int = 2,
) -> list[dict]:
    """Detect recurring debit payments grouped by merchant_key.

    Cadence rules (based on median gap between consecutive transactions):
      - "monthly" : 25-35 days
      - "weekly"  : 6-8 days
      - Otherwise : skipped (not classified as recurring).

    Amount stability: coefficient of variation (stdev / mean) must be <= 0.10.

    Status:
      - "confirmed" : 3 or more occurrences
      - "possible"  : exactly 2 occurrences

    next_expected_date = last_date + round(median_gap) days.
    monthly_equivalent = typical_amount for monthly cadence;
                         typical_amount * 52 / 12 for weekly.

    Returns a list of dicts, one per detected recurring payment.
    """
    debits = df[df["direction"] == "debit"].copy()
    result = []

    for merchant_key, grp in debits.groupby("merchant_key"):
        if len(grp) < min_occurrences:
            continue

        grp_sorted = grp.sort_values("date")
        dates = [date.fromisoformat(str(d)) for d in grp_sorted["date"]]
        amounts = list(grp_sorted["amount"])

        if len(dates) < 2:
            continue

        gaps = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
        median_gap = statistics.median(gaps)

        if 25 <= median_gap <= 35:
            cadence = "monthly"
        elif 6 <= median_gap <= 8:
            cadence = "weekly"
        else:
            continue

        float_amounts = [float(a) for a in amounts]
        mean_amt = statistics.mean(float_amounts)
        if mean_amt == 0:
            continue

        cv = statistics.stdev(float_amounts) / mean_amt if len(float_amounts) >= 2 else 0.0
        if cv > 0.10:
            continue

        typical = _q(Decimal(str(round(mean_amt, 2))))
        status = "confirmed" if len(dates) >= 3 else "possible"
        category = str(grp["category"].mode().iloc[0]) if not grp.empty else "Others"
        next_date = dates[-1] + timedelta(days=round(median_gap))

        if cadence == "monthly":
            monthly_equiv = typical
        else:
            monthly_equiv = _q(Decimal(str(round(float(typical) * 52 / 12, 2))))

        result.append({
            "merchant_key": str(merchant_key),
            "category": category,
            "cadence": cadence,
            "status": status,
            "typical_amount": str(typical),
            "occurrences": len(dates),
            "first_date": str(dates[0]),
            "last_date": str(dates[-1]),
            "next_expected_date": str(next_date),
            "monthly_equivalent": str(monthly_equiv),
            "transaction_ids": list(grp_sorted["id"]),
        })

    return result
