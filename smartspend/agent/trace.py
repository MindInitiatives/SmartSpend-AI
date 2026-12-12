"""
smartspend/agent/trace.py
──────────────────────────
Write a JSONL trace file for each agent run.

Each line is a JSON object with an "event" key.  The file lives under
runs/<YYYYmmdd-HHMMSS>-<6 hex>.jsonl, relative to the repo root.

The API key is NEVER written to the trace (all events are screened).
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _safe(obj: Any) -> Any:
    """Recursively convert pydantic models and non-serialisable objects to plain dicts."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(i) for i in obj]
    # Pydantic v2 objects
    if hasattr(obj, "model_dump"):
        return _safe(obj.model_dump())
    # Fallback
    try:
        return json.loads(json.dumps(obj, default=str))
    except Exception:
        return str(obj)


class Tracer:
    """Write JSONL trace events, screening out the API key."""

    def __init__(self, api_key: str | None = None) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        slug = secrets.token_hex(3)
        runs_dir = _REPO_ROOT / "runs"
        runs_dir.mkdir(exist_ok=True)
        self.path = str(runs_dir / f"{ts}-{slug}.jsonl")
        self._api_key = api_key
        self._fh = open(self.path, "w", encoding="utf-8")

    def _write(self, event: str, **kwargs: Any) -> None:
        payload: dict[str, Any] = {"event": event}
        payload.update(_safe(kwargs))
        line = json.dumps(payload, ensure_ascii=False)
        # Screen out the API key (should never appear, but belt-and-braces)
        if self._api_key and self._api_key in line:
            line = line.replace(self._api_key, "[REDACTED]")
        self._fh.write(line + "\n")
        self._fh.flush()

    def run_start(
        self,
        question: str,
        model: str,
        categoriser: str,
    ) -> None:
        self._write(
            "run_start",
            question=question,
            model=model,
            categoriser=categoriser,
            git_commit=_git_hash(),
        )

    def llm_response(self, response: Any) -> None:
        content = []
        for block in response.content:
            if hasattr(block, "type"):
                if block.type == "text":
                    content.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": _safe(block.input),
                    })
                else:
                    content.append({"type": block.type})
            else:
                content.append(_safe(block))

        usage_obj = getattr(response, "usage", None)
        usage = {}
        if usage_obj is not None:
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", None),
                "output_tokens": getattr(usage_obj, "output_tokens", None),
            }

        self._write(
            "llm_response",
            stop_reason=response.stop_reason,
            content=content,
            usage=usage,
        )

    def tool_call(self, name: str, tool_input: dict) -> None:
        self._write("tool_call", name=name, input=_safe(tool_input))

    def tool_result(self, result: dict, duration_ms: float | None = None) -> None:
        self._write(
            "tool_result",
            result_id=result.get("result_id"),
            tool=result.get("tool"),
            is_error=result.get("is_error", False),
            data=_safe(result.get("data")),
            duration_ms=duration_ms,
        )

    def verify_event(self, check: dict) -> None:
        self._write("verify", **check)

    def final(self, status: str, answer: str, figures_check: dict) -> None:
        self._write("final", status=status, answer=answer, figures_check=figures_check)
        self._fh.close()
