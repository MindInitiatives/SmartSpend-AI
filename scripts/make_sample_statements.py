"""
scripts/make_sample_statements.py
───────────────────────────────────
Generates synthetic bank statement CSV files for evaluation and testing.
All data is entirely fictional. No real personal or financial information
is used.

Output directory: evals/statements/
  sample_a_ng_bank_style.csv      — Sept-Nov 2026, ng_bank_style format
  sample_a_ng_bank_style.truth.json
  sample_b_generic_signed.csv     — Oct-Nov 2026, generic_signed format
  sample_b_generic_signed.truth.json
  sample_c_edge_cases.csv         — edge cases for skip-row testing
  sample_c_edge_cases.truth.json

Fixed seed (42) for reproducibility.
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

# Allow running from repo root without installing
sys.path.insert(0, str(Path(__file__).parent.parent))

random.seed(42)

OUT_DIR = Path(__file__).parent.parent / "evals" / "statements"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NIGERIAN_NAMES = [
    "CHISOM OKAFOR", "EMEKA ADEYEMI", "JOHN BABATUNDE", "NGOZI IBRAHIM",
    "TUNDE ADESANYA", "GRACE NWOSU", "PETER OLALEKAN", "AMAKA EZE",
    "DAVID OKONKWO", "FATIMAH ALIYU", "SAMUEL ADELEKE", "BLESSING OCHUKO",
    "KEMI LAWAL", "FEMI BALOGUN", "UCHE OBI", "ADEOLA FASHOLA",
]


def _phone() -> str:
    prefix = random.choice(["0803", "0806", "0813", "0901", "0703", "0816"])
    return prefix + "".join(str(random.randint(0, 9)) for _ in range(7))


def _ft_ref() -> str:
    return "FT" + "".join(str(random.randint(0, 9)) for _ in range(10))


def _pos_terminal() -> str:
    return f"POS{random.randint(1000, 9999)}"


@dataclass
class Row:
    date: date
    narration: str
    debit: Decimal | None
    credit: Decimal | None
    true_category: str
    is_ambiguous: bool = False
    is_subscription: bool = False
    sub_merchant: str | None = None


# ─── sample_a: September-November 2026, ng_bank_style ────────────────────────

def _build_sample_a() -> list[Row]:
    rows: list[Row] = []

    def add(d: date, narration: str, debit=None, credit=None,
            cat: str = "Others", ambiguous: bool = False,
            subscription: bool = False, sub_merchant: str | None = None):
        rows.append(Row(
            date=d, narration=narration,
            debit=Decimal(str(debit)) if debit is not None else None,
            credit=Decimal(str(credit)) if credit is not None else None,
            true_category=cat, is_ambiguous=ambiguous,
            is_subscription=subscription, sub_merchant=sub_merchant,
        ))

    # ── September 2026 ────────────────────────────────────────────────────
    add(date(2026, 9, 1), "SALARY CREDIT SEPTEMBER 2026", credit=350000, cat="Income")
    add(date(2026, 9, 2), f"POS PURCHASE SHOPRITE LEKKI {_pos_terminal()}", debit=18500, cat="Groceries")
    add(date(2026, 9, 3), f"UBER TRIP VI {_ft_ref()}", debit=2300, cat="Transport")
    add(date(2026, 9, 4), f"MTN AIRTIME {_phone()}", debit=1000, cat="Airtime")
    add(date(2026, 9, 5), "NETFLIX SUBSCRIPTION MONTHLY", debit=4500, cat="Subscription",
        subscription=True, sub_merchant="Netflix")
    add(date(2026, 9, 5), "SPOTIFY PREMIUM MONTHLY", debit=2000, cat="Subscription",
        subscription=True, sub_merchant="Spotify")
    add(date(2026, 9, 6), "DSTV PREMIUM SUBSCRIPTION", debit=24500, cat="Bills",
        subscription=True, sub_merchant="DSTV")
    add(date(2026, 9, 7), f"CHICKEN REPUBLIC VICTORIA ISLAND {_pos_terminal()}", debit=4800, cat="Food")
    add(date(2026, 9, 8), "TOTAL ENERGIES IKOYI", debit=15000, cat="Transport")
    add(date(2026, 9, 9), f"BOLT TRIP VI {_ft_ref()}", debit=1800, cat="Transport")
    add(date(2026, 9, 10),
        f"NIP TRF TO {random.choice(NIGERIAN_NAMES)} {_phone()} {_ft_ref()}",
        debit=25000, cat="Allowance", ambiguous=True)
    add(date(2026, 9, 11), f"AIRTEL DATA VTU {_phone()}", debit=2500, cat="Airtime")
    add(date(2026, 9, 12), f"MAMA CASS IKOYI {_pos_terminal()}", debit=3200, cat="Food")
    add(date(2026, 9, 13), "MEDPLUS PHARMACY LEKKI", debit=8500, cat="Health")
    add(date(2026, 9, 14),
        f"OPAY TRANSFER TO ACCOUNT {_ft_ref()}",
        debit=5000, cat="Services", ambiguous=True)
    add(date(2026, 9, 15), "EKEDC PREPAID METER 1234567890", debit=10000, cat="Bills")
    add(date(2026, 9, 15),
        f"REFUND UBER TRIP {_ft_ref()}",
        credit=1500, cat="Income")
    add(date(2026, 9, 16),
        f"POS PURCHASE TERMINAL 2033 LEKKI",
        debit=7500, cat="Others", ambiguous=True)
    add(date(2026, 9, 17), f"UBER TRIP IKEJA {_ft_ref()}", debit=1500, cat="Transport")
    add(date(2026, 9, 18),
        f"NIP TRF TO BUSINESS ACCOUNT {_ft_ref()}",
        debit=15000, cat="Others", ambiguous=True)
    add(date(2026, 9, 19), f"THE PLACE RESTAURANT VI {_pos_terminal()}", debit=5500, cat="Food")
    add(date(2026, 9, 20), f"JUMIA ONLINE PURCHASE {_ft_ref()}", debit=12000, cat="Services")
    add(date(2026, 9, 21), f"BOLT RIDE SURULERE {_ft_ref()}", debit=900, cat="Transport")
    add(date(2026, 9, 22), f"POS PURCHASE SPAR IKEJA {_pos_terminal()}", debit=22000, cat="Groceries")
    add(date(2026, 9, 23), "RCCG TITHE SEPTEMBER", debit=10000, cat="Charity")
    add(date(2026, 9, 24), "TRANSFER TO MAMA UPKEEP", debit=20000, cat="Allowance")
    add(date(2026, 9, 25), "WINNERS CHAPEL OFFERING", debit=2000, cat="Charity")
    add(date(2026, 9, 26),
        f"NIP DEBIT TO {random.choice(NIGERIAN_NAMES)} {_phone()} {_ft_ref()}",
        debit=5000, cat="Others", ambiguous=True)
    add(date(2026, 9, 27), f"KFC LEKKI PHASE 1 {_pos_terminal()}", debit=6500, cat="Food")
    add(date(2026, 9, 28),
        f"INTERBANK TRANSFER ABC{random.randint(10000,99999)}",
        debit=8000, cat="Others", ambiguous=True)
    add(date(2026, 9, 29), f"GLO AIRTIME {_phone()}", debit=500, cat="Airtime")
    add(date(2026, 9, 29), f"POS PURCHASE JUSTRITE MAGODO {_pos_terminal()}", debit=14000, cat="Groceries")
    add(date(2026, 9, 30), "DEBIT CARD MAINTENANCE FEE", debit=100, cat="Bills", ambiguous=True)

    # ── October 2026 ──────────────────────────────────────────────────────
    add(date(2026, 10, 1), "SALARY CREDIT OCTOBER 2026", credit=350000, cat="Income")
    add(date(2026, 10, 2), f"POS PURCHASE EBEANO IKOYI {_pos_terminal()}", debit=21000, cat="Groceries")
    add(date(2026, 10, 3), f"BOLT TRIP IKEJA {_ft_ref()}", debit=2100, cat="Transport")
    add(date(2026, 10, 4), f"MTN AIRTIME {_phone()}", debit=1500, cat="Airtime")
    add(date(2026, 10, 5), "NETFLIX SUBSCRIPTION MONTHLY", debit=4500, cat="Subscription",
        subscription=True, sub_merchant="Netflix")
    add(date(2026, 10, 5), "SPOTIFY PREMIUM MONTHLY", debit=2000, cat="Subscription",
        subscription=True, sub_merchant="Spotify")
    add(date(2026, 10, 6), "DSTV PREMIUM SUBSCRIPTION", debit=24500, cat="Bills",
        subscription=True, sub_merchant="DSTV")
    add(date(2026, 10, 7), f"SWEET SENSATION LEKKI {_pos_terminal()}", debit=3900, cat="Food")
    add(date(2026, 10, 8), "TOTAL ENERGIES LEKKI", debit=18000, cat="Transport")
    add(date(2026, 10, 9), f"UBER TRIP IKEJA {_ft_ref()}", debit=2500, cat="Transport")
    add(date(2026, 10, 10),
        f"NIP TRF TO {random.choice(NIGERIAN_NAMES)} {_phone()} {_ft_ref()}",
        debit=30000, cat="Allowance", ambiguous=True)
    add(date(2026, 10, 11), f"AIRTEL AIRTIME {_phone()}", debit=1000, cat="Airtime")
    add(date(2026, 10, 12), f"TASTEE FRIED CHICKEN SURULERE {_pos_terminal()}", debit=4200, cat="Food")
    add(date(2026, 10, 13), "HEALTHPLUS PHARMACY IKEJA", debit=6500, cat="Health")
    add(date(2026, 10, 14),
        f"WEB PURCHASE 4521 MERCHANT {_ft_ref()}",
        debit=9000, cat="Others", ambiguous=True)
    add(date(2026, 10, 15), "EKEDC PREPAID TOKEN 2345678901", debit=12000, cat="Bills")
    add(date(2026, 10, 16), f"BOLT RIDE VI {_ft_ref()}", debit=1200, cat="Transport")
    add(date(2026, 10, 17), f"POS PURCHASE SHOPRITE IKEJA {_pos_terminal()}", debit=16000, cat="Groceries")
    add(date(2026, 10, 18), "RCCG OFFERING OCTOBER", debit=5000, cat="Charity")
    add(date(2026, 10, 19), "TRANSFER MAMA SCHOOL FEES", debit=45000, cat="Allowance")
    add(date(2026, 10, 20),
        f"REFUND SHOPRITE LEKKI {_ft_ref()}",
        credit=3200, cat="Income")
    add(date(2026, 10, 21), f"DOMINOS PIZZA VI {_pos_terminal()}", debit=7800, cat="Food")
    add(date(2026, 10, 22), f"UBER TRIP LEKKI {_ft_ref()}", debit=1900, cat="Transport")
    add(date(2026, 10, 23), f"9MOBILE DATA RENEWAL {_phone()}", debit=3000, cat="Airtime")
    add(date(2026, 10, 24), f"PIGGYVEST SAVINGS {_ft_ref()}", debit=10000, cat="Services")
    add(date(2026, 10, 25),
        f"MISCELLANEOUS DEBIT ADJ {_ft_ref()}",
        debit=500, cat="Others", ambiguous=True)
    add(date(2026, 10, 26), f"MR BIGGS IKEJA {_pos_terminal()}", debit=2800, cat="Food")
    add(date(2026, 10, 27), f"GRAND SQUARE LEKKI {_pos_terminal()}", debit=19500, cat="Groceries")
    add(date(2026, 10, 28), f"SPECTRANET INTERNET {_ft_ref()}", debit=15000, cat="Airtime")
    add(date(2026, 10, 29), f"BOLT RIDE AJAH {_ft_ref()}", debit=2200, cat="Transport")
    add(date(2026, 10, 30), "DEEPER LIFE DONATION", debit=3000, cat="Charity")

    # ── November 2026 — intentional increase in Food, Transport + hospital ─
    add(date(2026, 11, 1), "SALARY CREDIT NOVEMBER 2026", credit=350000, cat="Income")
    add(date(2026, 11, 2), f"POS PURCHASE SHOPRITE LEKKI {_pos_terminal()}", debit=24000, cat="Groceries")
    add(date(2026, 11, 3), f"UBER TRIP LEKKI {_ft_ref()}", debit=3200, cat="Transport")
    add(date(2026, 11, 4), f"MTN AIRTIME {_phone()}", debit=2000, cat="Airtime")
    add(date(2026, 11, 5), "NETFLIX SUBSCRIPTION MONTHLY", debit=4500, cat="Subscription",
        subscription=True, sub_merchant="Netflix")
    add(date(2026, 11, 5), "SPOTIFY PREMIUM MONTHLY", debit=2000, cat="Subscription",
        subscription=True, sub_merchant="Spotify")
    add(date(2026, 11, 6), "DSTV PREMIUM SUBSCRIPTION", debit=24500, cat="Bills",
        subscription=True, sub_merchant="DSTV")
    add(date(2026, 11, 7), f"CHICKEN REPUBLIC VI {_pos_terminal()}", debit=5200, cat="Food")
    # November hospital bill (November increase cause 1)
    add(date(2026, 11, 10), "REDDINGTON HOSPITAL LEKKI", debit=82500, cat="Health")
    add(date(2026, 11, 11), f"UBER TRIP HOSPITAL {_ft_ref()}", debit=3500, cat="Transport")
    add(date(2026, 11, 11), f"ALPHA PHARMA LEKKI {_pos_terminal()}", debit=12000, cat="Health")
    add(date(2026, 11, 12), f"UBER TRIP VI {_ft_ref()}", debit=2800, cat="Transport")
    add(date(2026, 11, 12), f"KFC LEKKI {_pos_terminal()}", debit=6800, cat="Food")
    add(date(2026, 11, 13), f"BOLT RIDE IKEJA {_ft_ref()}", debit=2100, cat="Transport")
    add(date(2026, 11, 14),
        f"NIP TRF TO {random.choice(NIGERIAN_NAMES)} {_phone()} {_ft_ref()}",
        debit=20000, cat="Allowance", ambiguous=True)
    add(date(2026, 11, 14), f"THE PLACE RESTAURANT LEKKI {_pos_terminal()}", debit=7200, cat="Food")
    add(date(2026, 11, 15), "EKEDC PREPAID 3456789012", debit=10000, cat="Bills")
    add(date(2026, 11, 15),
        f"CREDIT ADJUSTMENT NETFLIX {_ft_ref()}",
        credit=4500, cat="Income")
    add(date(2026, 11, 16), f"BOLT TRIP LEKKI {_ft_ref()}", debit=1900, cat="Transport")
    add(date(2026, 11, 16), f"SWEET SENSATION VI {_pos_terminal()}", debit=4100, cat="Food")
    add(date(2026, 11, 17), f"POS PURCHASE EBEANO LEKKI {_pos_terminal()}", debit=27000, cat="Groceries")
    add(date(2026, 11, 18), f"UBER TRIP SURULERE {_ft_ref()}", debit=2600, cat="Transport")
    add(date(2026, 11, 18), f"MAMA CASS SURULERE {_pos_terminal()}", debit=3800, cat="Food")
    add(date(2026, 11, 19), "RCCG TITHE NOVEMBER", debit=10000, cat="Charity")
    add(date(2026, 11, 20), "TRANSFER TO MAMA UPKEEP", debit=20000, cat="Allowance")
    add(date(2026, 11, 21), f"BOLT RIDE VI {_ft_ref()}", debit=1700, cat="Transport")
    add(date(2026, 11, 22), f"KILIMANJARO LEKKI {_pos_terminal()}", debit=5600, cat="Food")
    add(date(2026, 11, 22), f"AIRTEL AIRTIME {_phone()}", debit=1500, cat="Airtime")
    add(date(2026, 11, 23),
        f"POS PURCHASE TERMINAL 7042 AJAH",
        debit=6000, cat="Others", ambiguous=True)
    add(date(2026, 11, 24), f"PIGGYVEST INVESTMENT {_ft_ref()}", debit=15000, cat="Services")
    add(date(2026, 11, 25), "DEEPER LIFE DONATION NOVEMBER", debit=3000, cat="Charity")
    add(date(2026, 11, 26), f"UBER TRIP IKEJA {_ft_ref()}", debit=3100, cat="Transport")
    add(date(2026, 11, 27), f"TANTALIZER IKEJA {_pos_terminal()}", debit=4300, cat="Food")
    add(date(2026, 11, 28), f"GLO AIRTIME {_phone()}", debit=1000, cat="Airtime")
    add(date(2026, 11, 29), f"BOLT TRIP LEKKI {_ft_ref()}", debit=2400, cat="Transport")
    add(date(2026, 11, 30), "DEBIT CARD MAINTENANCE FEE", debit=100, cat="Bills")

    return rows


def _write_ng_bank_style(rows: list[Row], out_path: Path) -> list[dict]:
    """Write CSV; return list of row dicts with injected row_number (1-indexed)."""
    balance = Decimal("120000.00")
    fieldnames = ["Trans Date", "Value Date", "Narration", "Debit", "Credit", "Balance"]
    written = []

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows, start=1):
            if row.debit is not None:
                balance -= row.debit
            elif row.credit is not None:
                balance += row.credit
            writer.writerow({
                "Trans Date": row.date.strftime("%d/%m/%Y"),
                "Value Date": row.date.strftime("%d/%m/%Y"),
                "Narration": row.narration,
                "Debit": f"{row.debit:,.2f}" if row.debit is not None else "",
                "Credit": f"{row.credit:,.2f}" if row.credit is not None else "",
                "Balance": f"{balance:,.2f}",
            })
            written.append({"row_number": i, "row": row})
    return written


def _build_truth_a(written: list[dict]) -> dict:
    true_category: dict[str, str] = {}
    subscriptions: list[dict] = {}
    ambiguous_rows: list[int] = []
    sub_seen: dict[str, dict] = {}

    for item in written:
        rn = item["row_number"]
        row: Row = item["row"]
        true_category[str(rn)] = row.true_category
        if row.is_ambiguous:
            ambiguous_rows.append(rn)
        if row.is_subscription and row.sub_merchant:
            m = row.sub_merchant
            if m not in sub_seen:
                amt = row.debit if row.debit is not None else row.credit
                sub_seen[m] = {
                    "merchant": m,
                    "cadence": "monthly",
                    "amount": str(amt),
                    "example_row": rn,
                }

    return {
        "true_category": true_category,
        "subscriptions": list(sub_seen.values()),
        "ambiguous_rows": ambiguous_rows,
        "november_increase_causes": [
            "Hospital bill: REDDINGTON HOSPITAL LEKKI, row containing debit 82500.00 on 10/11/2026",
            "Increased Food spending in November: 8 food transactions vs 4 in September",
            "Increased Transport spending in November: 10 transport transactions vs 5 in September",
        ],
    }


# ─── sample_b: October-November 2026, generic_signed ────────────────────────

def _build_sample_b() -> list[dict]:
    """Return list of dicts with keys: date, description, amount, true_category."""
    rows = []

    def add(d: date, desc: str, amount: Decimal, cat: str):
        rows.append({"date": d, "description": desc, "amount": amount, "true_category": cat})

    # positive = debit (expense), negative = credit (income)
    add(date(2026, 10, 1), "SALARY OCTOBER 2026", Decimal("-450000"), "Income")
    add(date(2026, 10, 3), f"POS HUBMART LEKKI {_pos_terminal()}", Decimal("22000"), "Groceries")
    add(date(2026, 10, 4), f"BOLT TRIP VI {_ft_ref()}", Decimal("1800"), "Transport")
    add(date(2026, 10, 5), "SHOWMAX SUBSCRIPTION", Decimal("2200"), "Subscription")
    add(date(2026, 10, 5), "APPLE MUSIC MONTHLY", Decimal("1500"), "Subscription")
    add(date(2026, 10, 6), f"AIRTEL AIRTIME {_phone()}", Decimal("1000"), "Airtime")
    add(date(2026, 10, 7), f"SWEET SENSATION LEKKI {_pos_terminal()}", Decimal("3800"), "Food")
    add(date(2026, 10, 8), "IPNX INTERNET SUBSCRIPTION", Decimal("18000"), "Airtime")
    add(date(2026, 10, 10), f"UBER TRIP IKEJA {_ft_ref()}", Decimal("2300"), "Transport")
    add(date(2026, 10, 10), "CANVA PRO MONTHLY", Decimal("1500"), "Subscription")
    add(date(2026, 10, 11), f"KONGA PURCHASE {_ft_ref()}", Decimal("15000"), "Services")
    add(date(2026, 10, 12), f"MTN AIRTIME {_phone()}", Decimal("2000"), "Airtime")
    add(date(2026, 10, 14), f"MR BIGGS IKEJA {_pos_terminal()}", Decimal("2600"), "Food")
    add(date(2026, 10, 15), "EKEDC PREPAID ELECTRICITY", Decimal("8000"), "Bills")
    add(date(2026, 10, 16), f"POS PURCHASE SPAR IKEJA {_pos_terminal()}", Decimal("17000"), "Groceries")
    add(date(2026, 10, 18), f"BOLT RIDE SURULERE {_ft_ref()}", Decimal("1300"), "Transport")
    add(date(2026, 10, 20), "RCCG OFFERING", Decimal("5000"), "Charity")
    add(date(2026, 10, 22), f"KFC LEKKI {_pos_terminal()}", Decimal("5500"), "Food")
    add(date(2026, 10, 24), f"OPAY TRANSFER {_ft_ref()}", Decimal("10000"), "Services")
    add(date(2026, 10, 25), f"UBER TRIP LEKKI {_ft_ref()}", Decimal("2100"), "Transport")
    add(date(2026, 10, 26), f"REFUND KONGA PURCHASE {_ft_ref()}", Decimal("-8000"), "Income")
    add(date(2026, 10, 28), f"GLO AIRTIME {_phone()}", Decimal("500"), "Airtime")
    add(date(2026, 10, 30), f"CHICKEN REPUBLIC SURULERE {_pos_terminal()}", Decimal("4200"), "Food")
    add(date(2026, 11, 1), "SALARY NOVEMBER 2026", Decimal("-450000"), "Income")
    add(date(2026, 11, 3), f"POS HUBMART IKEJA {_pos_terminal()}", Decimal("19500"), "Groceries")
    add(date(2026, 11, 4), f"BOLT TRIP VI {_ft_ref()}", Decimal("2200"), "Transport")
    add(date(2026, 11, 5), "SHOWMAX SUBSCRIPTION", Decimal("2200"), "Subscription")
    add(date(2026, 11, 5), "APPLE MUSIC MONTHLY", Decimal("1500"), "Subscription")
    add(date(2026, 11, 7), f"THE PLACE RESTAURANT VI {_pos_terminal()}", Decimal("6500"), "Food")
    add(date(2026, 11, 8), f"AIRTEL AIRTIME {_phone()}", Decimal("1500"), "Airtime")
    add(date(2026, 11, 10), "CANVA PRO MONTHLY", Decimal("1500"), "Subscription")
    add(date(2026, 11, 10), "IPNX INTERNET SUBSCRIPTION", Decimal("18000"), "Airtime")
    add(date(2026, 11, 12), f"UBER TRIP IKEJA {_ft_ref()}", Decimal("2700"), "Transport")
    add(date(2026, 11, 14), f"POS PURCHASE SPAR LEKKI {_pos_terminal()}", Decimal("23000"), "Groceries")
    add(date(2026, 11, 15), "EKEDC PREPAID ELECTRICITY", Decimal("9000"), "Bills")
    add(date(2026, 11, 18), f"KILIMANJARO LEKKI {_pos_terminal()}", Decimal("4800"), "Food")
    add(date(2026, 11, 20), f"BOLT RIDE AJAH {_ft_ref()}", Decimal("1800"), "Transport")
    add(date(2026, 11, 22), f"MTN AIRTIME {_phone()}", Decimal("2000"), "Airtime")
    add(date(2026, 11, 24), f"SWEET SENSATION IKEJA {_pos_terminal()}", Decimal("3500"), "Food")
    add(date(2026, 11, 26), "RCCG OFFERING NOVEMBER", Decimal("5000"), "Charity")
    add(date(2026, 11, 28), f"PIGGYVEST SAVINGS {_ft_ref()}", Decimal("20000"), "Services")

    return rows


def _write_generic_signed(rows: list[dict], out_path: Path) -> None:
    fieldnames = ["Date", "Description", "Amount"]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "Date": row["date"].strftime("%d/%m/%Y"),
                "Description": row["description"],
                "Amount": f"{row['amount']:.2f}",
            })


def _build_truth_b(rows: list[dict]) -> dict:
    true_category = {str(i + 1): r["true_category"] for i, r in enumerate(rows)}
    sub_merchants = ["Showmax", "Apple Music", "Canva", "IPNX"]
    subscriptions = [
        {"merchant": m, "cadence": "monthly"}
        for m in sub_merchants
    ]
    return {
        "true_category": true_category,
        "subscriptions": subscriptions,
        "ambiguous_rows": [],
        "november_increase_causes": [],
    }


# ─── sample_c: edge cases ────────────────────────────────────────────────────

def _write_sample_c(out_path: Path) -> dict:
    """Write edge-case CSV and return truth dict with skipped row info."""
    fieldnames = ["Date", "Description", "Amount"]
    rows_meta = []

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        def w(date_s: str, desc: str, amount: str):
            writer.writerow({"Date": date_s, "Description": desc, "Amount": amount})

        # Row 1: blank amount → skipped
        w("01/11/2026", "Opening Balance", "")
        rows_meta.append({"row_number": 1, "skipped": True, "reason": "blank amount"})

        # Row 2: bad date → skipped
        w("32/13/2026", "SALARY CREDIT", "-350000.00")
        rows_meta.append({"row_number": 2, "skipped": True, "reason": "unparseable date"})

        # Row 3: ₦ symbol → parsed successfully
        w("15/11/2026", "POS PURCHASE SHOPRITE LEKKI", "₦15,000.00")
        rows_meta.append({"row_number": 3, "skipped": False, "true_category": "Groceries"})

        # Row 4: parentheses notation → parsed as credit (negative = income)
        w("20/11/2026", "REFUND FROM SHOPRITE", "(5,000.00)")
        rows_meta.append({"row_number": 4, "skipped": False, "true_category": "Income"})

        # Row 5: NGN prefix → parsed successfully
        w("25/11/2026", "UBER TRIP VI", "NGN 2,300.00")
        rows_meta.append({"row_number": 5, "skipped": False, "true_category": "Transport"})

        # Row 6: blank description → skipped
        w("28/11/2026", "", "5000.00")
        rows_meta.append({"row_number": 6, "skipped": True, "reason": "blank description"})

        # Row 7: extra column → skipped (more columns than header)
        # Written manually since csv.writer would handle it normally
        fh.seek(0, 2)  # seek to end before writing raw line
        import io as _io  # noqa: PLC0415
        pass  # written below outside of DictWriter context

    # Append the extra-column row directly as raw text
    with open(out_path, "a", newline="", encoding="utf-8") as fh:
        fh.write("01/12/2026,EXTRA COL ROW,2000.00,UNEXPECTED\n")
    rows_meta.append({"row_number": 7, "skipped": True, "reason": "unexpected column count"})

    skipped_rows = [r for r in rows_meta if r.get("skipped")]
    good_rows = [r for r in rows_meta if not r.get("skipped")]

    truth = {
        "skipped_rows": [
            {"row_number": r["row_number"], "reason": r["reason"]}
            for r in skipped_rows
        ],
        "true_category": {
            str(r["row_number"]): r["true_category"]
            for r in good_rows
        },
    }
    return truth


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    # sample_a
    rows_a = _build_sample_a()
    path_a = OUT_DIR / "sample_a_ng_bank_style.csv"
    written_a = _write_ng_bank_style(rows_a, path_a)
    truth_a = _build_truth_a(written_a)
    with open(OUT_DIR / "sample_a_ng_bank_style.truth.json", "w") as f:
        json.dump(truth_a, f, indent=2)
    print(f"sample_a: {len(rows_a)} rows written to {path_a}")

    # sample_b
    rows_b = _build_sample_b()
    path_b = OUT_DIR / "sample_b_generic_signed.csv"
    _write_generic_signed(rows_b, path_b)
    truth_b = _build_truth_b(rows_b)
    with open(OUT_DIR / "sample_b_generic_signed.truth.json", "w") as f:
        json.dump(truth_b, f, indent=2)
    print(f"sample_b: {len(rows_b)} rows written to {path_b}")

    # sample_c
    path_c = OUT_DIR / "sample_c_edge_cases.csv"
    truth_c = _write_sample_c(path_c)
    with open(OUT_DIR / "sample_c_edge_cases.truth.json", "w") as f:
        json.dump(truth_c, f, indent=2)
    skipped_count = len(truth_c["skipped_rows"])
    good_count = len(truth_c["true_category"])
    print(f"sample_c: {good_count} valid rows, {skipped_count} skipped rows written to {path_c}")


if __name__ == "__main__":
    main()
