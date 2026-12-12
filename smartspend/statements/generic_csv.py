"""
smartspend/statements/generic_csv.py
──────────────────────────────────────
Config-driven CSV parser. Each format is described by a JSON file in
smartspend/statements/formats/ with these keys:

  name            — format identifier used in the registry
  date_column     — header name of the date field
  date_formats    — list of strptime format strings tried in order (day-first)
  description_column — header name of the narration/description field
  amount_column   — (signed) header name; positive = debit, negative = credit
                    OR use debit_column + credit_column instead
  debit_column    — header name of the debit amount (optional)
  credit_column   — header name of the credit amount (optional)
  balance_column  — header name of the running balance (optional)
  reference_column — header name of a reference/transaction ref (optional)
  currency        — default "NGN" (informational only)

Amount strings accepted: "1,234.56", "₦1,234.56", "NGN 1,234.56",
"(1,234.56)" as negative, blank/whitespace → skipped row.

Transaction ids are deterministic: sha256(file_sha256 + row_number +
date + amount + description) truncated to 16 hex chars. Reloading the
same file produces identical ids.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from smartspend.classifier.base import Transaction
from smartspend.statements.base import ParseResult, ParsedRow, SkippedRow


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_txn_id(
    file_sha256: str,
    row_number: int,
    txn_date: date,
    amount: Decimal,
    description: str,
) -> str:
    h = hashlib.sha256()
    h.update(file_sha256.encode())
    h.update(str(row_number).encode())
    h.update(str(txn_date).encode())
    h.update(str(amount).encode())
    h.update(description.encode())
    return h.hexdigest()[:16]


_CURRENCY_RE = re.compile(r'^(?:₦|NGN)\s*', re.IGNORECASE)


def _parse_amount(raw: str) -> Decimal | None:
    """Parse a currency amount string to Decimal; return None for blank input."""
    s = raw.strip()
    if not s:
        return None
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()
    s = _CURRENCY_RE.sub("", s).strip()
    s = s.replace(",", "")
    try:
        value = Decimal(s)
        return -value if negative else value
    except InvalidOperation:
        return None


def _parse_date(raw: str, formats: list[str]) -> date | None:
    s = raw.strip()
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


class GenericCsvParser:
    """Config-driven parser for a single CSV format."""

    def __init__(self, config: dict) -> None:
        self.name: str = config["name"]
        self._date_col: str = config["date_column"]
        self._date_formats: list[str] = config["date_formats"]
        self._desc_col: str = config["description_column"]
        self._amount_col: str | None = config.get("amount_column")
        self._debit_col: str | None = config.get("debit_column")
        self._credit_col: str | None = config.get("credit_column")
        self._balance_col: str | None = config.get("balance_column")

    def can_parse(self, header: list[str]) -> bool:
        norm = {h.strip().lower() for h in header}
        required = {self._date_col.lower(), self._desc_col.lower()}
        if self._amount_col:
            required.add(self._amount_col.lower())
        else:
            required.add(self._debit_col.lower())  # type: ignore[union-attr]
            required.add(self._credit_col.lower())  # type: ignore[union-attr]
        return required.issubset(norm)

    def parse(self, path: str) -> ParseResult:
        p = Path(path)
        sha256 = _file_sha256(p)
        parsed_rows: list[ParsedRow] = []
        skipped: list[SkippedRow] = []

        with open(p, newline="", encoding="utf-8-sig") as fh:
            raw_reader = csv.reader(fh)
            header = [h.strip() for h in next(raw_reader)]
            reader = csv.DictReader(fh, fieldnames=header)
            # Build a normalised lookup so column access is case-insensitive
            # (actual values are taken verbatim; only the key lookup is normalised)
            col_map = {h.lower(): h for h in header}

            def _get(row: dict, col_name: str) -> str:
                actual = col_map.get(col_name.lower(), col_name)
                return (row.get(actual) or "").strip()

            n_header = len(header)

            for row_number, raw_row in enumerate(reader, start=1):
                # DictReader puts extra columns under None key
                if None in raw_row:
                    n_got = n_header + len(raw_row[None])
                    skipped.append(SkippedRow(
                        row_number=row_number,
                        reason=f"unexpected column count (got {n_got}, expected {n_header})",
                        raw={k: v for k, v in raw_row.items() if k is not None},
                    ))
                    continue

                raw_norm = {k.strip(): (v or "").strip()
                            for k, v in raw_row.items() if k}

                result = self._parse_row(
                    raw_norm, row_number, sha256,
                    lambda col: _get(raw_norm, col),
                )
                if isinstance(result, ParsedRow):
                    parsed_rows.append(result)
                else:
                    skipped.append(result)

        return ParseResult(parsed_rows=parsed_rows, skipped=skipped)

    def _parse_row(
        self,
        raw: dict[str, str],
        row_number: int,
        sha256: str,
        get: "callable[[str], str]",
    ) -> "ParsedRow | SkippedRow":

        def skip(reason: str) -> SkippedRow:
            return SkippedRow(row_number=row_number, reason=reason, raw=raw)

        # ── Date ──────────────────────────────────────────────────────────────
        raw_date = get(self._date_col)
        if not raw_date:
            return skip("blank date")
        txn_date = _parse_date(raw_date, self._date_formats)
        if txn_date is None:
            return skip(f"unparseable date: '{raw_date}'")

        # ── Description ───────────────────────────────────────────────────────
        description = get(self._desc_col)
        if not description:
            return skip("blank description")

        # ── Amount / direction ────────────────────────────────────────────────
        if self._amount_col:
            raw_amt = get(self._amount_col)
            amount = _parse_amount(raw_amt)
            if amount is None:
                return skip(f"blank amount")
            if amount == Decimal("0"):
                return skip("zero amount")
            direction: str
            if amount > 0:
                direction = "debit"
            else:
                direction = "credit"
                amount = -amount
        else:
            raw_debit = get(self._debit_col)   # type: ignore[arg-type]
            raw_credit = get(self._credit_col)  # type: ignore[arg-type]
            debit_val = _parse_amount(raw_debit)
            credit_val = _parse_amount(raw_credit)
            if debit_val is None and credit_val is None:
                return skip("no debit or credit amount")
            if debit_val is not None and credit_val is not None:
                return skip("both debit and credit columns have values")
            if debit_val is not None:
                direction = "debit"
                amount = abs(debit_val)
            else:
                direction = "credit"
                amount = abs(credit_val)  # type: ignore[arg-type]

        # ── Balance (optional) ────────────────────────────────────────────────
        balance: Decimal | None = None
        if self._balance_col:
            raw_bal = get(self._balance_col)
            balance = _parse_amount(raw_bal)

        txn_id = _make_txn_id(sha256, row_number, txn_date, amount, description)
        txn = Transaction(
            id=txn_id,
            date=txn_date,
            description=description,
            amount=amount,
            direction=direction,  # type: ignore[arg-type]
            balance=balance,
        )
        return ParsedRow(transaction=txn, row_number=row_number, raw=raw)
