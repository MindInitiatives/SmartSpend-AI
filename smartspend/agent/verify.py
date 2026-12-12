"""
smartspend/agent/verify.py
───────────────────────────
Verify that every figure in the agent's answer appears in a tool result.

Extracted numbers include ₦-prefixed amounts, comma-formatted numbers,
percentages, and plain decimals.  Dates (YYYY-MM-DD) and result IDs
(R1, R2 …) are intentionally ignored.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Match number-like strings in answer text.
# Groups: the raw matched string.
_NUM_RE = re.compile(
    r"""
    (?<![A-Za-z\d])          # not preceded by a letter or digit (avoid partial matches)
    ₦\s*[\d,]+(?:\.\d+)?    # ₦ amount
    |
    [\d,]+\.\d+              # decimal (at least one digit after .)
    |
    [\d,]{2,}                # integer with at least one comma OR >= 2 digits
    (?![\d,])                # not followed by more digits
    (?:%)?                   # optional % suffix
    """,
    re.VERBOSE,
)

# Patterns to skip: dates and result IDs
_SKIP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}$"      # date
    r"|^R\d+$"                  # result ID
)


def _to_float(raw: str) -> float | None:
    """Normalise a raw number string to float; return None if un-parseable."""
    s = raw.strip()
    s = s.lstrip("₦").strip()
    s = s.rstrip("%").strip()
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _collect_numbers_from_obj(obj: Any) -> set[float]:
    """Recursively collect all float/int values from a JSON-serialisable object."""
    found: set[float] = set()
    if isinstance(obj, (int, float)):
        try:
            found.add(float(obj))
        except (ValueError, OverflowError):
            pass
    elif isinstance(obj, str):
        # Try to parse numbers embedded in strings (amounts stored as "94500.00")
        v = _to_float(obj)
        if v is not None:
            found.add(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            found.update(_collect_numbers_from_obj(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.update(_collect_numbers_from_obj(item))
    return found


def extract_numbers(text: str) -> list[tuple[str, float]]:
    """Return (raw_string, float_value) pairs for all numbers in *text*,
    excluding dates and result IDs."""
    results = []
    for m in _NUM_RE.finditer(text):
        raw = m.group(0).strip()
        if _SKIP_RE.match(raw.strip()):
            continue
        val = _to_float(raw)
        if val is None:
            continue
        # Skip tiny integers (1, 2, 3 …) that are almost always counts not figures
        if val < 10 and "." not in raw and "₦" not in raw and "," not in raw:
            continue
        results.append((raw, val))
    return results


def verify(answer: str, tool_results: list[dict]) -> dict:
    """Check that every figure in *answer* appears in some tool result.

    Returns {"verified": [...], "unverified": [...]}, where each entry is
    {"raw": "₦94,500.00", "value": 94500.0, "result_id": "R4" | None}.
    """
    # Collect all numeric values from tool results
    result_values: dict[float, str] = {}  # value -> result_id
    for tr in tool_results:
        rid = tr.get("result_id", "?")
        for v in _collect_numbers_from_obj(tr.get("data")):
            if v not in result_values:
                result_values[v] = rid

    numbers = extract_numbers(answer)
    verified = []
    unverified = []
    for raw, val in numbers:
        if val in result_values:
            verified.append({"raw": raw, "value": val, "result_id": result_values[val]})
        else:
            # Try approximate match (float rounding)
            match = None
            for rv in result_values:
                if abs(rv - val) < 0.015:
                    match = result_values[rv]
                    break
            if match:
                verified.append({"raw": raw, "value": val, "result_id": match})
            else:
                unverified.append({"raw": raw, "value": val, "result_id": None})

    return {"verified": verified, "unverified": unverified}
