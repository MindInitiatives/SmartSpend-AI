"""
smartspend/statements/base.py
──────────────────────────────
Core data types and the StatementParser protocol.

Every skipped row must include a reason — silent drops are not allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from smartspend.classifier.base import Transaction


@dataclass
class SkippedRow:
    """A CSV row that could not be turned into a Transaction."""

    row_number: int
    reason: str
    raw: dict[str, str]


@dataclass
class ParsedRow:
    """A successfully parsed row with its transaction and original data."""

    transaction: Transaction
    row_number: int
    raw: dict[str, str]


@dataclass
class ParseResult:
    """Output of a statement parse: good rows and skipped rows."""

    parsed_rows: list[ParsedRow]
    skipped: list[SkippedRow]

    @property
    def transactions(self) -> list[Transaction]:
        return [r.transaction for r in self.parsed_rows]


class StatementParser(Protocol):
    """Interface every format parser must satisfy."""

    name: str

    def can_parse(self, header: list[str]) -> bool:
        """Return True if this parser can handle the given CSV header."""
        ...

    def parse(self, path: str) -> ParseResult:
        """Parse the file at path and return all rows; never drop silently."""
        ...
