"""
smartspend/agent/tools.py
──────────────────────────
Tool registry for the SmartSpend agent.

Each tool has: name, description, JSON input_schema, and a handler.
Results are wrapped as {"result_id": "R<n>", "tool": name, "data": ...,
"is_error": bool}.

Security:
- load_statement only reads files under evals/statements/ or
  SMARTSPEND_STATEMENTS_DIR; any other path returns an error.
- No tool writes anywhere except the SQLite store.
- Nothing can move money or contact a bank.
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

_STATEMENTS_ROOT: Path = (
    Path(os.environ.get("SMARTSPEND_STATEMENTS_DIR", ""))
    if os.environ.get("SMARTSPEND_STATEMENTS_DIR")
    else Path(__file__).resolve().parent.parent.parent / "evals" / "statements"
)

# ── Tool definitions (JSON schema format for the Anthropic API) ────────────

TOOL_DEFINITIONS = [
    {
        "name": "load_statement",
        "description": (
            "Parse a CSV bank statement and store it.  Returns statement_id. "
            "Files must be under the allowed statements directory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative path to the CSV file."},
                "bank_format": {"type": "string", "description": "Optional format override (e.g. ng_bank_style)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "categorise_transactions",
        "description": "Run the categoriser on all transactions in a statement. Must be called before analysis tools.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "get_review_queue",
        "description": "Return all transactions flagged needs_review for a statement.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "spending_summary",
        "description": "Summarise debit spending, optionally filtered to a month range.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
                "start": {"type": "string", "description": "YYYY-MM, inclusive."},
                "end":   {"type": "string", "description": "YYYY-MM, inclusive."},
                "group_by": {"type": "string", "enum": ["category", "merchant", "month"],
                             "description": "Default: category."},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "income_summary",
        "description": "Summarise credit income, split into refunds and other income.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
                "start": {"type": "string"},
                "end":   {"type": "string"},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "monthly_totals",
        "description": "Return per-month spend, income and net for a statement.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "compare_periods",
        "description": "Compare debit spending between two months (YYYY-MM).",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
                "period_a": {"type": "string", "description": "YYYY-MM"},
                "period_b": {"type": "string", "description": "YYYY-MM"},
            },
            "required": ["statement_id", "period_a", "period_b"],
        },
    },
    {
        "name": "top_merchants",
        "description": "Top n merchants by total debit spend in a date range.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
                "start": {"type": "string"},
                "end":   {"type": "string"},
                "n": {"type": "integer", "description": "Max results (default 5)."},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "find_recurring",
        "description": "Detect recurring payments (subscriptions, weekly charges, etc.).",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
            },
            "required": ["statement_id"],
        },
    },
    {
        "name": "list_transactions",
        "description": "List transactions for a statement, with optional filters.",
        "input_schema": {
            "type": "object",
            "properties": {
                "statement_id": {"type": "string"},
                "category": {"type": "string"},
                "merchant": {"type": "string", "description": "Partial merchant_key match."},
                "start":    {"type": "string"},
                "end":      {"type": "string"},
                "needs_review": {"type": "boolean"},
                "limit": {"type": "integer", "description": "Max rows; capped at 50."},
            },
            "required": ["statement_id"],
        },
    },
]


# ── Registry ────────────────────────────────────────────────────────────────

class ToolRegistry:
    """Stateful tool handler.  One instance per agent run."""

    def __init__(self, store: Any, categoriser_name: str) -> None:
        self._store = store
        self._categoriser_name = categoriser_name
        self._counter = 0
        self._frames: dict[str, Any] = {}

    def _next_id(self) -> str:
        self._counter += 1
        return f"R{self._counter}"

    def _result(self, tool_name: str, data: Any, is_error: bool = False) -> dict:
        return {
            "result_id": self._next_id(),
            "tool": tool_name,
            "data": data,
            "is_error": is_error,
        }

    def execute(self, tool_name: str, tool_input: dict) -> dict:
        """Dispatch to the right handler; always return a result dict, never raise."""
        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None:
            return self._result(tool_name, f"Unknown tool: {tool_name!r}", is_error=True)
        try:
            data = handler(**tool_input)
            return self._result(tool_name, data)
        except Exception as exc:
            return self._result(tool_name, str(exc), is_error=True)

    # ── helpers ────────────────────────────────────────────────────────────────

    def _require_frame(self, statement_id: str) -> Any:
        """Return the cached DataFrame or raise if not yet categorised."""
        if statement_id not in self._frames:
            raise ValueError(
                f"Statement {statement_id!r} has not been categorised; "
                "call categorise_transactions first."
            )
        return self._frames[statement_id]

    def _resolve_path(self, path: str) -> Path:
        """Resolve path and reject anything outside the allowed root."""
        p = Path(path)
        if not p.is_absolute():
            p = Path.cwd() / p
        p = p.resolve()
        allowed = _STATEMENTS_ROOT.resolve()
        try:
            p.relative_to(allowed)
        except ValueError:
            raise ValueError(
                f"Path {str(p)!r} is outside the allowed statements directory "
                f"({str(allowed)!r}).  Set SMARTSPEND_STATEMENTS_DIR to allow another location."
            )
        return p

    # ── handlers ───────────────────────────────────────────────────────────────

    def _tool_load_statement(self, path: str, bank_format: str | None = None) -> dict:
        p = self._resolve_path(path)
        stmt_id = self._store.load_statement(str(p), bank_format=bank_format)
        # Count rows
        rows = self._store._conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE statement_id = ?", (stmt_id,)
        ).fetchone()[0]
        skipped = self._store._conn.execute(
            "SELECT n_skipped FROM statements WHERE id = ?", (stmt_id,)
        ).fetchone()["n_skipped"]
        return {"statement_id": stmt_id, "rows_loaded": rows, "rows_skipped": skipped}

    def _tool_categorise_transactions(self, statement_id: str) -> dict:
        from smartspend.classifier import get_categoriser
        from smartspend.classifier.base import Transaction
        from smartspend.analysis.frame import build_frame
        from datetime import date as _date

        rows = self._store._conn.execute(
            "SELECT id, date, description, amount, direction FROM transactions WHERE statement_id = ?",
            (statement_id,),
        ).fetchall()
        if not rows:
            raise ValueError(f"No transactions found for statement {statement_id!r}.")

        txns = [
            Transaction(
                id=r["id"],
                date=_date.fromisoformat(r["date"]),
                description=r["description"],
                amount=Decimal(r["amount"]),
                direction=r["direction"],  # type: ignore[arg-type]
            )
            for r in rows
        ]
        cat = get_categoriser(self._categoriser_name)
        preds = cat.categorise(txns)

        for pred in preds:
            self._store.add_prediction(pred, self._categoriser_name)

        df = build_frame(self._store, statement_id)
        self._frames[statement_id] = df

        nr = int(df["needs_review"].sum())
        return {
            "statement_id": statement_id,
            "categorised": len(preds),
            "needs_review": nr,
        }

    def _tool_get_review_queue(self, statement_id: str) -> dict:
        df = self._require_frame(statement_id)
        queue = df[df["needs_review"]].copy()
        rows = []
        for _, r in queue.iterrows():
            rows.append({
                "id": r["id"],
                "date": r["date"],
                "description": r["description"],
                "amount": str(r["amount"]),
                "category": r["category"],
                "confidence": round(float(r["confidence"]), 4) if r["confidence"] is not None else None,
                "source": r["source"],
            })
        return {"statement_id": statement_id, "count": len(rows), "transactions": rows}

    def _tool_spending_summary(
        self,
        statement_id: str,
        start: str | None = None,
        end: str | None = None,
        group_by: str = "category",
    ) -> dict:
        from smartspend.analysis.spending import spending_summary
        df = self._require_frame(statement_id)
        return spending_summary(df, start=start, end=end, group_by=group_by)

    def _tool_income_summary(
        self,
        statement_id: str,
        start: str | None = None,
        end: str | None = None,
    ) -> dict:
        from smartspend.analysis.spending import income_summary, monthly_totals
        df = self._require_frame(statement_id)
        months = sorted(df["month"].unique())
        s = start or (months[0] if months else "")
        e = end or (months[-1] if months else "")
        return income_summary(df, s, e)

    def _tool_monthly_totals(self, statement_id: str) -> dict:
        from smartspend.analysis.spending import monthly_totals
        df = self._require_frame(statement_id)
        return {"statement_id": statement_id, "totals": monthly_totals(df)}

    def _tool_compare_periods(
        self, statement_id: str, period_a: str, period_b: str
    ) -> dict:
        from smartspend.analysis.spending import compare_periods
        df = self._require_frame(statement_id)
        return compare_periods(df, period_a, period_b)

    def _tool_top_merchants(
        self,
        statement_id: str,
        start: str | None = None,
        end: str | None = None,
        n: int = 5,
    ) -> dict:
        from smartspend.analysis.spending import top_merchants
        df = self._require_frame(statement_id)
        months = sorted(df["month"].unique())
        s = start or (months[0] if months else "")
        e = end or (months[-1] if months else "")
        return {"statement_id": statement_id, "merchants": top_merchants(df, s, e, n=n)}

    def _tool_find_recurring(self, statement_id: str) -> dict:
        from smartspend.analysis.recurring import find_recurring
        df = self._require_frame(statement_id)
        return {"statement_id": statement_id, "recurring": find_recurring(df)}

    def _tool_list_transactions(
        self,
        statement_id: str,
        category: str | None = None,
        merchant: str | None = None,
        start: str | None = None,
        end: str | None = None,
        needs_review: bool | None = None,
        limit: int = 20,
    ) -> dict:
        df = self._require_frame(statement_id)
        limit = min(int(limit), 50)

        mask = [True] * len(df)
        filtered = df.copy()
        if category:
            filtered = filtered[filtered["category"] == category]
        if merchant:
            filtered = filtered[filtered["merchant_key"].str.contains(merchant, case=False, na=False)]
        if start:
            filtered = filtered[filtered["month"] >= start]
        if end:
            filtered = filtered[filtered["month"] <= end]
        if needs_review is not None:
            filtered = filtered[filtered["needs_review"] == needs_review]

        rows = []
        for _, r in filtered.head(limit).iterrows():
            rows.append({
                "id": r["id"],
                "date": r["date"],
                "description": r["description"],
                "amount": str(r["amount"]),
                "direction": r["direction"],
                "category": r["category"],
                "merchant_key": r["merchant_key"],
                "needs_review": bool(r["needs_review"]),
                "source": r["source"],
            })
        return {
            "statement_id": statement_id,
            "count": len(rows),
            "total_matching": len(filtered),
            "transactions": rows,
        }
