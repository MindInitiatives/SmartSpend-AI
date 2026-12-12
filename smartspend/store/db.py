"""
smartspend/store/db.py
───────────────────────
SQLite-backed store for statements, transactions, predictions and
corrections.  Uses only the standard-library sqlite3 module.

Default DB path: var/smartspend.db  (relative to the working directory).
Override with the SMARTSPEND_DB environment variable.

Loading the same file twice (same SHA-256) is idempotent: the existing
statement id is returned and no duplicate rows are inserted.

The effective_categories view returns, for every transaction, the
corrected category when one exists and the predicted category otherwise.

export_corrections() writes a CSV suitable for model retraining.
Amounts and balances are deliberately excluded from the export.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from smartspend.classifier.base import Prediction
from smartspend.statements.base import ParseResult
from smartspend.statements.registry import get_parser
from src.utils.text_cleaner import clean_text

# Repo root is two packages above this file (smartspend/store/db.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_DB_PATH: Path = (
    Path(os.environ.get("SMARTSPEND_DB", ""))
    if os.environ.get("SMARTSPEND_DB")
    else _REPO_ROOT / "var" / "smartspend.db"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS statements (
    id          TEXT PRIMARY KEY,
    source_path TEXT,
    file_sha256 TEXT UNIQUE,
    format      TEXT,
    loaded_at   TEXT,
    n_rows      INTEGER,
    n_skipped   INTEGER
);

CREATE TABLE IF NOT EXISTS transactions (
    id           TEXT PRIMARY KEY,
    statement_id TEXT REFERENCES statements(id),
    row_number   INTEGER,
    date         TEXT,
    description  TEXT,
    amount       TEXT,
    direction    TEXT,
    balance      TEXT,
    raw_json     TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    transaction_id TEXT PRIMARY KEY REFERENCES transactions(id),
    category       TEXT,
    confidence     REAL,
    source         TEXT,
    needs_review   INTEGER,
    top_k_json     TEXT,
    model_name     TEXT,
    created_at     TEXT
);

CREATE TABLE IF NOT EXISTS corrections (
    transaction_id     TEXT PRIMARY KEY REFERENCES transactions(id),
    original_category  TEXT,
    corrected_category TEXT,
    corrected_at       TEXT,
    note               TEXT
);

CREATE VIEW IF NOT EXISTS effective_categories AS
SELECT
    t.id              AS transaction_id,
    t.description,
    COALESCE(c.corrected_category, p.category) AS category,
    CASE
        WHEN c.corrected_category IS NOT NULL THEN 'correction'
        ELSE COALESCE(p.source, 'unpredicted')
    END AS source
FROM transactions t
LEFT JOIN predictions p ON t.id = p.transaction_id
LEFT JOIN corrections c ON t.id = c.transaction_id;
"""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SmartSpendStore:
    """Read/write store for parsed statements and their classifications."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            path = _DEFAULT_DB_PATH
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ── context manager ────────────────────────────────────────────────────

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SmartSpendStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ── statements ─────────────────────────────────────────────────────────

    def load_statement(
        self,
        path: str,
        bank_format: str | None = None,
    ) -> str:
        """Parse and store a CSV statement.  Returns the statement id.

        Idempotent: if the file has already been loaded (same SHA-256),
        the existing statement id is returned without inserting any rows.
        """
        file_path = Path(path)
        sha256 = _file_sha256(file_path)

        row = self._conn.execute(
            "SELECT id FROM statements WHERE file_sha256 = ?", (sha256,)
        ).fetchone()
        if row:
            return row["id"]

        # Read header to detect format
        import csv as _csv
        with open(file_path, newline="", encoding="utf-8-sig") as fh:
            header = [h.strip() for h in next(_csv.reader(fh))]

        parser = get_parser(header, bank_format)
        result: ParseResult = parser.parse(str(file_path))

        stmt_id = str(uuid.uuid4())
        self._conn.execute(
            "INSERT INTO statements VALUES (?,?,?,?,?,?,?)",
            (
                stmt_id,
                str(file_path),
                sha256,
                parser.name,
                _now_iso(),
                len(result.parsed_rows),
                len(result.skipped),
            ),
        )

        for pr in result.parsed_rows:
            t = pr.transaction
            self._conn.execute(
                "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    t.id,
                    stmt_id,
                    pr.row_number,
                    str(t.date),
                    t.description,
                    str(t.amount),
                    t.direction,
                    str(t.balance) if t.balance is not None else None,
                    json.dumps(pr.raw),
                ),
            )

        self._conn.commit()
        return stmt_id

    # ── predictions ────────────────────────────────────────────────────────

    def add_prediction(self, prediction: Prediction, model_name: str) -> None:
        """Store a prediction (or replace an existing one for the same transaction)."""
        self._conn.execute(
            """INSERT OR REPLACE INTO predictions
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                prediction.transaction_id,
                prediction.category,
                prediction.confidence,
                prediction.source,
                int(prediction.needs_review),
                json.dumps(prediction.top_k),
                model_name,
                _now_iso(),
            ),
        )
        self._conn.commit()

    # ── corrections ────────────────────────────────────────────────────────

    def add_correction(
        self,
        transaction_id: str,
        original_category: str,
        corrected_category: str,
        corrected_at: str | None = None,
        note: str | None = None,
    ) -> None:
        """Record a human correction (or replace an existing one)."""
        self._conn.execute(
            """INSERT OR REPLACE INTO corrections
               VALUES (?,?,?,?,?)""",
            (
                transaction_id,
                original_category,
                corrected_category,
                corrected_at or _now_iso(),
                note,
            ),
        )
        self._conn.commit()

    # ── queries ────────────────────────────────────────────────────────────

    def get_effective_categories(
        self, statement_id: str
    ) -> list[dict]:
        """Return the effective (corrected or predicted) category per transaction."""
        rows = self._conn.execute(
            """SELECT ec.*
               FROM effective_categories ec
               JOIN transactions t ON ec.transaction_id = t.id
               WHERE t.statement_id = ?""",
            (statement_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── export ─────────────────────────────────────────────────────────────

    def export_corrections(self, output_path: str) -> int:
        """Write corrections CSV for retraining; returns number of rows written.

        Columns: cleaned_text, raw_description, original_category,
        corrected_category, corrected_at.  Amounts and balances are
        deliberately excluded to avoid leaking financial data.
        """
        rows = self._conn.execute(
            """SELECT t.description, c.original_category,
                      c.corrected_category, c.corrected_at
               FROM corrections c
               JOIN transactions t ON c.transaction_id = t.id
               ORDER BY c.corrected_at""",
        ).fetchall()

        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "cleaned_text",
                    "raw_description",
                    "original_category",
                    "corrected_category",
                    "corrected_at",
                ],
            )
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "cleaned_text": clean_text(r["description"]),
                        "raw_description": r["description"],
                        "original_category": r["original_category"],
                        "corrected_category": r["corrected_category"],
                        "corrected_at": r["corrected_at"],
                    }
                )

        return len(rows)
