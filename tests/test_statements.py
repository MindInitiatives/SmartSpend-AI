"""
tests/test_statements.py
─────────────────────────
Fast unit tests for the statements parser.  No model weights needed.
"""

from __future__ import annotations

import csv
import textwrap
from decimal import Decimal
from pathlib import Path

import pytest

from smartspend.statements.base import ParseResult, ParsedRow, SkippedRow
from smartspend.statements.generic_csv import GenericCsvParser, _parse_amount
from smartspend.statements.registry import get_parser

EVALS = Path(__file__).parent.parent / "evals" / "statements"


# ── amount parsing ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("1234.56",         Decimal("1234.56")),
    ("1,234.56",        Decimal("1234.56")),
    ("₦1,234.56",       Decimal("1234.56")),
    ("₦ 1,234.56",      Decimal("1234.56")),
    ("NGN 1,234.56",    Decimal("1234.56")),
    ("ngn 1,234.56",    Decimal("1234.56")),
    ("(1,234.56)",      Decimal("-1234.56")),
    ("( 500.00 )",      Decimal("-500.00")),
    ("-350000.00",      Decimal("-350000.00")),
    ("",                None),
    ("   ",             None),
])
def test_parse_amount_variants(raw, expected):
    assert _parse_amount(raw) == expected


# ── generic_signed format ─────────────────────────────────────────────────────

def _make_signed_csv(tmp_path: Path, rows: list[tuple]) -> Path:
    p = tmp_path / "test.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Date", "Description", "Amount"])
        for r in rows:
            w.writerow(r)
    return p


def test_generic_signed_parses_basic(tmp_path):
    p = _make_signed_csv(tmp_path, [
        ("01/10/2026", "SHOPRITE LEKKI", "15000.00"),
        ("02/10/2026", "SALARY CREDIT", "-350000.00"),
    ])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    parser = get_parser(header)
    assert parser.name == "generic_signed"
    result = parser.parse(str(p))
    assert len(result.skipped) == 0
    assert len(result.transactions) == 2
    t0 = result.transactions[0]
    assert t0.direction == "debit"
    assert t0.amount == Decimal("15000.00")
    t1 = result.transactions[1]
    assert t1.direction == "credit"
    assert t1.amount == Decimal("350000.00")


def test_generic_signed_parens_is_credit(tmp_path):
    p = _make_signed_csv(tmp_path, [("15/10/2026", "REFUND", "(3000.00)")])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert result.transactions[0].direction == "credit"
    assert result.transactions[0].amount == Decimal("3000.00")


# ── ng_bank_style format ──────────────────────────────────────────────────────

def _make_ng_csv(tmp_path: Path, rows: list[tuple]) -> Path:
    p = tmp_path / "ng.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Trans Date", "Value Date", "Narration", "Debit", "Credit", "Balance"])
        for r in rows:
            w.writerow(r)
    return p


def test_ng_bank_style_parses_basic(tmp_path):
    p = _make_ng_csv(tmp_path, [
        ("01/09/2026", "01/09/2026", "SALARY CREDIT", "", "350000.00", "470000.00"),
        ("02/09/2026", "02/09/2026", "SHOPRITE LEKKI", "18500.00", "", "451500.00"),
    ])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    parser = get_parser(header)
    assert parser.name == "ng_bank_style"
    result = parser.parse(str(p))
    assert len(result.skipped) == 0
    txns = result.transactions
    assert txns[0].direction == "credit"
    assert txns[0].amount == Decimal("350000.00")
    assert txns[0].balance == Decimal("470000.00")
    assert txns[1].direction == "debit"
    assert txns[1].amount == Decimal("18500.00")


def test_ng_bank_style_skips_both_blank(tmp_path):
    p = _make_ng_csv(tmp_path, [
        ("01/09/2026", "01/09/2026", "OPENING BALANCE", "", "", "120000.00"),
        ("02/09/2026", "02/09/2026", "SHOPRITE", "5000.00", "", "115000.00"),
    ])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert len(result.skipped) == 1
    assert result.skipped[0].row_number == 1
    assert "no debit or credit" in result.skipped[0].reason
    assert len(result.transactions) == 1


# ── skipped rows always have reasons ─────────────────────────────────────────

def test_skipped_blank_amount(tmp_path):
    p = _make_signed_csv(tmp_path, [("01/10/2026", "Opening Balance", "")])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert len(result.skipped) == 1
    assert result.skipped[0].reason  # non-empty reason
    assert "blank" in result.skipped[0].reason.lower()


def test_skipped_bad_date(tmp_path):
    p = _make_signed_csv(tmp_path, [("32/13/2026", "SALARY", "-350000")])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert len(result.skipped) == 1
    assert "32/13/2026" in result.skipped[0].reason


def test_skipped_blank_description(tmp_path):
    p = _make_signed_csv(tmp_path, [("01/10/2026", "", "5000.00")])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert len(result.skipped) == 1
    assert "description" in result.skipped[0].reason.lower()


# ── auto-detect and explicit override ────────────────────────────────────────

def test_auto_detect_generic_signed():
    parser = get_parser(["Date", "Description", "Amount"])
    assert parser.name == "generic_signed"


def test_auto_detect_ng_bank_style():
    parser = get_parser(["Trans Date", "Value Date", "Narration", "Debit", "Credit", "Balance"])
    assert parser.name == "ng_bank_style"


def test_explicit_override():
    parser = get_parser(["Date", "Description", "Amount"], bank_format="generic_signed")
    assert parser.name == "generic_signed"


def test_unknown_format_error_message():
    with pytest.raises(ValueError) as exc_info:
        get_parser(["Foo", "Bar", "Baz"])
    msg = str(exc_info.value)
    assert "Known formats" in msg
    assert "generic_signed" in msg
    assert "ng_bank_style" in msg


def test_unknown_explicit_format_error():
    with pytest.raises(ValueError, match="Unknown format"):
        get_parser(["Date", "Description", "Amount"], bank_format="nonexistent_bank")


# ── deterministic ids ─────────────────────────────────────────────────────────

def test_deterministic_ids_across_two_loads(tmp_path):
    p = _make_signed_csv(tmp_path, [
        ("01/10/2026", "SHOPRITE LEKKI", "15000.00"),
        ("02/10/2026", "UBER TRIP VI", "2300.00"),
    ])
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    parser = get_parser(header)
    ids_1 = [t.id for t in parser.parse(str(p)).transactions]
    ids_2 = [t.id for t in parser.parse(str(p)).transactions]
    assert ids_1 == ids_2
    assert all(len(i) == 16 for i in ids_1)


# ── sample statements ─────────────────────────────────────────────────────────

def _header_of(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [h.strip() for h in next(csv.reader(f))]


def test_sample_a_parses_zero_skipped():
    path = EVALS / "sample_a_ng_bank_style.csv"
    result = get_parser(_header_of(path)).parse(str(path))
    assert result.skipped == [], f"Unexpected skipped rows: {result.skipped}"
    assert len(result.transactions) == 100


def test_sample_b_parses_zero_skipped():
    path = EVALS / "sample_b_generic_signed.csv"
    result = get_parser(_header_of(path)).parse(str(path))
    assert result.skipped == [], f"Unexpected skipped rows: {result.skipped}"
    assert len(result.transactions) == 41


def test_sample_c_has_skipped_rows():
    path = EVALS / "sample_c_edge_cases.csv"
    result = get_parser(_header_of(path)).parse(str(path))
    assert len(result.skipped) == 4
    assert len(result.transactions) == 3
    for s in result.skipped:
        assert s.reason, "Every skipped row must have a non-empty reason"


def test_extra_column_row_is_skipped(tmp_path):
    p = tmp_path / "extra.csv"
    with open(p, "w", newline="") as f:
        f.write("Date,Description,Amount\n")
        f.write("01/10/2026,NORMAL ROW,5000.00\n")
        f.write("02/10/2026,EXTRA COLS,8000.00,SURPRISE\n")  # 4 cols vs 3
        f.write("03/10/2026,ANOTHER NORMAL,3000.00\n")
    with open(p, newline="") as f:
        header = [h.strip() for h in next(csv.reader(f))]
    result = get_parser(header).parse(str(p))
    assert len(result.transactions) == 2
    assert len(result.skipped) == 1
    assert "unexpected column count" in result.skipped[0].reason
    assert "got 4" in result.skipped[0].reason
    assert "expected 3" in result.skipped[0].reason
