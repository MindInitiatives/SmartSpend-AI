"""
smartspend/analysis/spending.py
────────────────────────────────
Spending, income, and period-comparison summaries.

All arithmetic uses Decimal.  Money is quantised to 0.01 (ROUND_HALF_UP).
Percentages are rounded to 1 decimal place.

IMPORTANT: spending_summary totals are GROSS of refunds.  Refunds are credits
and are therefore excluded from debit-only spending figures; they are not
deducted from the total.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Optional

import pandas as pd

_ZERO = Decimal("0")
_CENT = Decimal("0.01")

# Maps the public group_by name to the DataFrame column name.
_GROUP_COL: dict[str, str] = {
    "category": "category",
    "merchant": "merchant_key",
    "month": "month",
}


def _q(d: Decimal) -> Decimal:
    return d.quantize(_CENT, rounding=ROUND_HALF_UP)


def _fmt(d: Decimal) -> str:
    return str(_q(d))


def _pct(numerator: Decimal, denominator: Decimal) -> Optional[float]:
    """Return numerator/denominator * 100 as a float (1 dp), or None if denominator is 0."""
    if denominator == _ZERO:
        return None
    return round(float(numerator / denominator * 100), 1)


def _sum_amounts(series: "pd.Series") -> Decimal:
    return sum(series, _ZERO)


def spending_summary(
    df: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
    group_by: str = "category",
) -> dict:
    """Summarise debit spending, optionally filtered to a month range.

    start / end are "YYYY-MM" strings (inclusive).  Credits are never counted.
    group_by is one of "category", "merchant", "month".
    """
    col = _GROUP_COL.get(group_by, group_by)
    debits = df[df["direction"] == "debit"].copy()
    if start:
        debits = debits[debits["month"] >= start]
    if end:
        debits = debits[debits["month"] <= end]

    total = _sum_amounts(debits["amount"]) if not debits.empty else _ZERO
    nr_mask = debits["needs_review"]
    nr_total = _sum_amounts(debits.loc[nr_mask, "amount"]) if nr_mask.any() else _ZERO
    nr_count = int(nr_mask.sum())

    rows = []
    if not debits.empty:
        for key, grp in debits.groupby(col):
            grp_total = _sum_amounts(grp["amount"])
            rows.append({
                "key": str(key),
                "total": _fmt(grp_total),
                "count": len(grp),
                "share_pct": round(float(grp_total / total * 100), 1) if total != _ZERO else 0.0,
            })
    rows.sort(key=lambda r: Decimal(r["total"]), reverse=True)

    if start or end:
        period = f"{start or ''} to {end or ''}".strip(" to")
        if start and end:
            period = f"{start} to {end}"
        elif start:
            period = f"from {start}"
        else:
            period = f"up to {end}"
    else:
        period = "all"

    return {
        "period": period,
        "total_spend": _fmt(total),
        "rows": rows,
        "needs_review_total": _fmt(nr_total),
        "needs_review_count": nr_count,
    }


def income_summary(df: pd.DataFrame, start: str, end: str) -> dict:
    """Summarise credit income for a month range.

    Spending totals returned by other functions are GROSS of refunds.
    Refunds (narration contains 'REFUND' or 'REVERSAL') are reported
    separately but are NOT deducted from debit spending figures.
    """
    credits = df[
        (df["direction"] == "credit")
        & (df["month"] >= start)
        & (df["month"] <= end)
    ].copy()

    is_refund = credits["description"].str.contains(
        r"REFUND|REVERSAL", case=False, regex=True, na=False
    )
    refunds = credits[is_refund]
    other = credits[~is_refund]

    refund_total = _sum_amounts(refunds["amount"]) if not refunds.empty else _ZERO
    other_total = _sum_amounts(other["amount"]) if not other.empty else _ZERO

    return {
        "period": f"{start} to {end}",
        "refund_total": _fmt(refund_total),
        "refund_count": len(refunds),
        "other_income_total": _fmt(other_total),
        "other_income_count": len(other),
        "total_credits": _fmt(refund_total + other_total),
    }


def monthly_totals(df: pd.DataFrame) -> list[dict]:
    """Per-month spend (debits), income (credits), and net (income minus spend)."""
    months = sorted(df["month"].unique())
    result = []
    for month in months:
        m_df = df[df["month"] == month]
        spend = _sum_amounts(m_df.loc[m_df["direction"] == "debit", "amount"])
        income = _sum_amounts(m_df.loc[m_df["direction"] == "credit", "amount"])
        result.append({
            "month": month,
            "spend": _fmt(spend),
            "income": _fmt(income),
            "net": _fmt(income - spend),
        })
    return result


def top_merchants(
    df: pd.DataFrame,
    start: str,
    end: str,
    n: int = 5,
) -> list[dict]:
    """Top n merchants by total debit spend in [start, end] (YYYY-MM)."""
    debits = df[
        (df["direction"] == "debit")
        & (df["month"] >= start)
        & (df["month"] <= end)
    ].copy()

    rows = []
    for key, grp in debits.groupby("merchant_key"):
        total = _sum_amounts(grp["amount"])
        category = grp["category"].mode().iloc[0] if not grp.empty else "Others"
        rows.append({
            "merchant_key": str(key),
            "total": _fmt(total),
            "count": len(grp),
            "category": str(category),
        })
    rows.sort(key=lambda r: Decimal(r["total"]), reverse=True)
    return rows[:n]


def compare_periods(
    df: pd.DataFrame,
    period_a: str,
    period_b: str,
) -> dict:
    """Compare debit spending between two months (YYYY-MM).

    Returns totals, absolute and percentage change, per-category breakdown
    sorted by absolute change descending, the five largest transactions in
    period_b for categories that increased, and the needs_review total in b.

    share_of_change_pct is null when the overall abs_change is zero.
    pct_change is null when a_total is zero.
    """
    a_df = df[(df["direction"] == "debit") & (df["month"] == period_a)]
    b_df = df[(df["direction"] == "debit") & (df["month"] == period_b)]

    a_total = _sum_amounts(a_df["amount"]) if not a_df.empty else _ZERO
    b_total = _sum_amounts(b_df["amount"]) if not b_df.empty else _ZERO
    abs_change = b_total - a_total
    pct_change = _pct(abs_change, a_total)

    all_cats = set()
    if not a_df.empty:
        all_cats.update(a_df["category"].unique())
    if not b_df.empty:
        all_cats.update(b_df["category"].unique())

    cat_rows = []
    for cat in all_cats:
        a_cat = _sum_amounts(a_df.loc[a_df["category"] == cat, "amount"]) if not a_df.empty else _ZERO
        b_cat = _sum_amounts(b_df.loc[b_df["category"] == cat, "amount"]) if not b_df.empty else _ZERO
        cat_abs = b_cat - a_cat
        cat_pct = _pct(cat_abs, a_cat)
        share = _pct(cat_abs, abs_change) if abs_change != _ZERO else None
        cat_rows.append({
            "category": cat,
            "a": _fmt(a_cat),
            "b": _fmt(b_cat),
            "abs_change": _fmt(cat_abs),
            "pct_change": cat_pct,
            "share_of_change_pct": share,
        })
    cat_rows.sort(key=lambda r: Decimal(r["abs_change"]), reverse=True)

    increased_cats = {r["category"] for r in cat_rows if Decimal(r["abs_change"]) > _ZERO}
    b_increased = b_df[b_df["category"].isin(increased_cats)].copy() if not b_df.empty else b_df
    b_increased_sorted = b_increased.sort_values("amount", ascending=False) if not b_increased.empty else b_increased

    top5 = []
    for _, row in b_increased_sorted.head(5).iterrows():
        top5.append({
            "id": row["id"],
            "date": row["date"],
            "description": row["description"],
            "amount": _fmt(row["amount"]),
        })

    nr_b = b_df[b_df["needs_review"]] if not b_df.empty else b_df
    nr_total_b = _sum_amounts(nr_b["amount"]) if not nr_b.empty else _ZERO

    return {
        "period_a": period_a,
        "period_b": period_b,
        "a_total": _fmt(a_total),
        "b_total": _fmt(b_total),
        "abs_change": _fmt(abs_change),
        "pct_change": pct_change,
        "categories": cat_rows,
        "largest_b_transactions_in_increased_categories": top5,
        "needs_review_total_in_b": _fmt(nr_total_b),
    }
