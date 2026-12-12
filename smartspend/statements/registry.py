"""
smartspend/statements/registry.py
───────────────────────────────────
Auto-detects the CSV format from the header row, or accepts an explicit
bank_format name override.

Adding support for a new bank requires only a new JSON file in
smartspend/statements/formats/ — no Python changes are needed.
The JSON file is loaded automatically at import time.
"""

from __future__ import annotations

import json
from pathlib import Path

from smartspend.statements.base import StatementParser
from smartspend.statements.generic_csv import GenericCsvParser

_FORMATS_DIR = Path(__file__).parent / "formats"


def _load_parsers() -> list[GenericCsvParser]:
    parsers = []
    for jf in sorted(_FORMATS_DIR.glob("*.json")):
        with open(jf) as f:
            config = json.load(f)
        parsers.append(GenericCsvParser(config))
    return parsers


_PARSERS: list[GenericCsvParser] = _load_parsers()


def get_parser(
    header: list[str],
    bank_format: str | None = None,
) -> StatementParser:
    """Return a parser for the given CSV header.

    Pass bank_format to override auto-detection.  If nothing matches,
    raises ValueError listing the known formats and the header it saw.
    """
    known = [p.name for p in _PARSERS]

    if bank_format is not None:
        for p in _PARSERS:
            if p.name == bank_format:
                return p
        raise ValueError(
            f"Unknown format '{bank_format}'. "
            f"Known formats: {known}"
        )

    for p in _PARSERS:
        if p.can_parse(header):
            return p

    raise ValueError(
        f"No parser matched header {header}. "
        f"Known formats: {known}. "
        "Add a new JSON file to smartspend/statements/formats/ to support it."
    )
