#!/usr/bin/env python3
"""
scripts/analysis_report.py
────────────────────────────
Load a statement, categorise it, and print every analysis output.

Usage:
    python scripts/analysis_report.py evals/statements/sample_a_ng_bank_style.csv
    python scripts/analysis_report.py evals/statements/sample_a_ng_bank_style.csv --categoriser truth
    python scripts/analysis_report.py evals/statements/sample_a_ng_bank_style.csv --categoriser composite
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

# Ensure the repo root is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smartspend.analysis.frame import build_frame, build_frame_from_truth
from smartspend.analysis.recurring import find_recurring
from smartspend.analysis.spending import (
    compare_periods,
    income_summary,
    monthly_totals,
    spending_summary,
    top_merchants,
)
from smartspend.store.db import SmartSpendStore


def _truth_path(csv_path: Path) -> Path | None:
    candidate = csv_path.with_suffix(".truth.json")
    return candidate if candidate.exists() else None


def _print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def _print_dict(d: dict, indent: int = 2) -> None:
    print(json.dumps(d, indent=indent, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartSpend analysis report")
    parser.add_argument("statement", help="Path to a CSV statement file")
    parser.add_argument(
        "--categoriser",
        choices=["distilbert", "rules", "composite", "stub", "truth"],
        default="truth",
        help="Categoriser to use (default: truth)",
    )
    args = parser.parse_args()

    csv_path = Path(args.statement).resolve()
    if not csv_path.exists():
        sys.exit(f"ERROR: file not found: {csv_path}")

    truth_path = _truth_path(csv_path)

    # ── Build the DataFrame ─────────────────────────────────────────────────

    if args.categoriser == "truth":
        if truth_path is None:
            sys.exit(f"ERROR: no truth file found next to {csv_path.name}")
        print(f"Loading {csv_path.name} with truth categories …")
        df = build_frame_from_truth(str(csv_path), str(truth_path))
    else:
        import os
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = tmp.name
        os.environ["SMARTSPEND_DB"] = db_path

        from smartspend.classifier import get_categoriser
        print(f"Loading {csv_path.name}, categoriser={args.categoriser} …")
        with SmartSpendStore(db_path) as store:
            stmt_id = store.load_statement(str(csv_path))
            # Categorise all debit transactions
            txns = []
            rows = store._conn.execute(
                "SELECT id, date, description, amount, direction FROM transactions WHERE statement_id = ?",
                (stmt_id,),
            ).fetchall()
            from smartspend.classifier.base import Transaction
            from datetime import date as _date
            for r in rows:
                txns.append(Transaction(
                    id=r["id"],
                    date=_date.fromisoformat(r["date"]),
                    description=r["description"],
                    amount=Decimal(r["amount"]),
                    direction=r["direction"],  # type: ignore[arg-type]
                ))
            cat = get_categoriser(args.categoriser)
            preds = cat.categorise(txns)
            model_name = args.categoriser
            for pred in preds:
                store.add_prediction(pred, model_name)
            df = build_frame(store, stmt_id)

    print(f"  {len(df)} transactions loaded.")

    # ── Determine months ────────────────────────────────────────────────────

    months = sorted(df["month"].unique())
    first_month = months[0] if months else ""
    last_month = months[-1] if months else ""

    # ── Monthly totals ──────────────────────────────────────────────────────

    _print_section("Monthly totals")
    for row in monthly_totals(df):
        print(f"  {row['month']}  spend={row['spend']}  income={row['income']}  net={row['net']}")

    # ── Spending summary (all, by category) ─────────────────────────────────

    _print_section("Spending summary – all months – by category")
    summary = spending_summary(df, group_by="category")
    print(f"  Total spend : {summary['total_spend']}")
    print(f"  Needs review: {summary['needs_review_total']}  ({summary['needs_review_count']} rows)")
    print(f"  {'Category':<20} {'Total':>12}  {'Count':>5}  {'Share%':>7}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*5}  {'-'*7}")
    for r in summary["rows"]:
        print(f"  {r['key']:<20} {r['total']:>12}  {r['count']:>5}  {r['share_pct']:>6.1f}%")

    # ── Top merchants ───────────────────────────────────────────────────────

    _print_section(f"Top 10 merchants ({first_month} – {last_month})")
    for r in top_merchants(df, first_month, last_month, n=10):
        print(f"  {r['merchant_key']:<30} {r['total']:>12}  {r['count']:>3}x  {r['category']}")

    # ── Income summary ──────────────────────────────────────────────────────

    _print_section(f"Income summary ({first_month} – {last_month})")
    _print_dict(income_summary(df, first_month, last_month))

    # ── Recurring payments ──────────────────────────────────────────────────

    _print_section("Recurring payments")
    for r in find_recurring(df):
        print(
            f"  {r['merchant_key']:<30}  {r['cadence']:<8}  "
            f"{r['status']:<10}  x{r['occurrences']}  "
            f"typical={r['typical_amount']}  monthly≈{r['monthly_equivalent']}"
        )

    # ── Period comparison (last two months) ─────────────────────────────────

    if len(months) >= 2:
        pa, pb = months[-2], months[-1]
        _print_section(f"Period comparison: {pa} vs {pb}")
        cp = compare_periods(df, pa, pb)
        print(f"  {pa} total : {cp['a_total']}")
        print(f"  {pb} total : {cp['b_total']}")
        print(f"  Abs change : {cp['abs_change']}")
        print(f"  Pct change : {cp['pct_change']}")
        print(f"\n  {'Category':<20} {'a':>12}  {'b':>12}  {'abs_chg':>12}  {'pct_chg':>8}  {'share%':>7}")
        print(f"  {'-'*20}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*7}")
        def _fmt_num(v: "float | None") -> str:
            return "n/a" if v is None else str(v)

        for r in cp["categories"]:
            print(
                f"  {r['category']:<20} {r['a']:>12}  {r['b']:>12}  "
                f"{r['abs_change']:>12}  {_fmt_num(r['pct_change']):>8}  "
                f"{_fmt_num(r['share_of_change_pct']):>7}"
            )
        print(f"\n  Largest {pb} transactions in increased categories:")
        for t in cp["largest_b_transactions_in_increased_categories"]:
            print(f"    {t['date']}  {t['description'][:45]:<45}  {t['amount']}")
        print(f"\n  Needs-review total in {pb}: {cp['needs_review_total_in_b']}")

    # ── Accuracy vs truth (non-truth categorisers) ───────────────────────────

    if args.categoriser != "truth" and truth_path is not None:
        _print_section("Accuracy vs truth")
        with open(truth_path) as fh:
            truth = json.load(fh)
        true_cats = truth["true_category"]
        ambiguous_rows = set(str(r) for r in truth.get("ambiguous_rows", []))

        import csv as _csv
        from smartspend.statements.registry import get_parser
        with open(csv_path, newline="", encoding="utf-8-sig") as fh:
            header = [h.strip() for h in next(_csv.reader(fh))]
        p = get_parser(header)
        result = p.parse(str(csv_path))
        row_to_id = {pr.row_number: pr.transaction.id for pr in result.parsed_rows}
        id_to_row = {v: k for k, v in row_to_id.items()}

        correct = 0
        total_debits = 0
        needs_review_count = 0
        ambiguous_flagged = 0
        disagreement_count = 0
        fallback_count = 0
        confusion = []

        df_map = df.set_index("id")
        for row_num, true_cat in true_cats.items():
            txn_id = row_to_id.get(int(row_num))
            if txn_id is None:
                continue
            if txn_id not in df_map.index:
                continue
            row = df_map.loc[txn_id]
            if row["direction"] != "debit":
                continue
            total_debits += 1
            pred_cat = row["category"]
            if pred_cat == true_cat:
                correct += 1
            else:
                confusion.append({
                    "row": row_num,
                    "description": row["description"],
                    "predicted": pred_cat,
                    "true": true_cat,
                    "confidence": row["confidence"],
                    "source": row["source"],
                })
            if row["needs_review"]:
                needs_review_count += 1
                if row_num in ambiguous_rows:
                    ambiguous_flagged += 1
            if row["source"] == "disagreement":
                disagreement_count += 1
            elif row["source"] == "rules_fallback":
                fallback_count += 1

        accuracy = round(100 * correct / total_debits, 1) if total_debits else 0
        print(f"  Accuracy        : {correct}/{total_debits} ({accuracy}%)")
        print(f"  Needs review    : {needs_review_count} rows")
        print(f"  Ambiguous flagged: {ambiguous_flagged}/{len(ambiguous_rows)}")
        print(f"  Source=disagreement: {disagreement_count}")
        print(f"  Source=rules_fallback: {fallback_count}")

        # ── Escalation breakdown ──────────────────────────────────────────────
        # Gather per-row correct/needs_review status
        all_rows_info = []
        for row_num, true_cat in true_cats.items():
            txn_id = row_to_id.get(int(row_num))
            if txn_id is None or txn_id not in df_map.index:
                continue
            row = df_map.loc[txn_id]
            if row["direction"] != "debit":
                continue
            is_correct = row["category"] == true_cat
            is_nr = bool(row["needs_review"])
            all_rows_info.append({
                "row": row_num,
                "description": row["description"],
                "predicted": row["category"],
                "true": true_cat,
                "confidence": row["confidence"],
                "source": row["source"],
                "correct": is_correct,
                "needs_review": is_nr,
            })

        silent_errors  = [r for r in all_rows_info if not r["correct"] and not r["needs_review"]]
        caught_errors  = [r for r in all_rows_info if not r["correct"] and r["needs_review"]]
        false_alarms   = [r for r in all_rows_info if r["correct"]     and r["needs_review"]]

        _print_section("Escalation breakdown")
        print(f"  Silent errors  (wrong, NOT flagged): {len(silent_errors)} rows  ← most dangerous")
        print(f"  Caught errors  (wrong AND flagged) : {len(caught_errors)} rows")
        print(f"  False alarms   (correct, flagged)  : {len(false_alarms)} rows")
        print(f"  Planted ambiguous rows flagged     : {ambiguous_flagged}/{len(ambiguous_rows)}")

        def _row_line(r: dict) -> str:
            conf_str = f"{r['confidence']:.3f}" if r["confidence"] is not None else "n/a"
            return (
                f"    row {r['row']:>3}  {r['description'][:38]:<38}  "
                f"pred={r['predicted']:<14}  true={r['true']:<14}  "
                f"conf={conf_str}  src={r['source']}"
            )

        if silent_errors:
            print(f"\n  Silent errors ({len(silent_errors)}):")
            for r in silent_errors:
                print(_row_line(r))

        if caught_errors:
            print(f"\n  Caught errors ({len(caught_errors)}):")
            for r in caught_errors:
                print(_row_line(r))

        if false_alarms:
            print(f"\n  False alarms ({len(false_alarms)}):")
            for r in false_alarms:
                print(_row_line(r))


if __name__ == "__main__":
    main()
