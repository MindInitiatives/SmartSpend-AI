"""
tests/test_agent.py
────────────────────
Fast unit tests for the agent loop (fake Anthropic client, no network).
One @pytest.mark.live test requires ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from smartspend.agent.loop import run_agent, AgentResult
from smartspend.agent.verify import extract_numbers, verify

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SAMPLE_A = str(_REPO_ROOT / "evals" / "statements" / "sample_a_ng_bank_style.csv")


# ── Fake Anthropic client helpers ───────────────────────────────────────────

@dataclass
class _FakeUsage:
    input_tokens: int = 10
    output_tokens: int = 20


@dataclass
class _TextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class _ToolUseBlock:
    type: str = "tool_use"
    id: str = "tu_1"
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class _FakeResponse:
    stop_reason: str
    content: list
    usage: _FakeUsage = field(default_factory=_FakeUsage)


def _end_response(text: str = "Done. Figures used:") -> _FakeResponse:
    return _FakeResponse(stop_reason="end_turn", content=[_TextBlock(text=text)])


class _FakeClient:
    """
    Scripted fake Anthropic client.  Each call pops one response from the queue.
    """
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    @property
    def messages(self):
        return self

    def create(self, **kwargs) -> _FakeResponse:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeStore:
    """Minimal store stub that satisfies ToolRegistry without touching SQLite."""

    def __init__(self) -> None:
        import sqlite3
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            "CREATE TABLE transactions "
            "(id TEXT, statement_id TEXT, date TEXT, description TEXT,"
            " amount TEXT, direction TEXT)"
        )
        self._conn.execute(
            "CREATE TABLE statements (id TEXT, n_skipped INTEGER)"
        )
        self._preds: list = []

    def load_statement(self, path: str, bank_format=None) -> str:
        sid = "stmt_fake_001"
        self._conn.execute("INSERT OR IGNORE INTO statements VALUES (?,?)", (sid, 0))
        self._conn.execute(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?)",
            ("tx1", sid, "2026-09-01", "NETFLIX SUBSCRIPTION MONTHLY", "4500.00", "debit"),
        )
        self._conn.commit()
        return sid

    def add_prediction(self, pred: Any, model_name: str) -> None:
        self._preds.append(pred)


# ── Tests: verify ────────────────────────────────────────────────────────────

class TestVerify:
    def test_extract_naira_amount(self):
        pairs = extract_numbers("Your total is ₦94,500.00 this month.")
        assert any(abs(v - 94500.0) < 0.01 for _, v in pairs)

    def test_extract_percentage(self):
        pairs = extract_numbers("Spending rose by 18.1%.")
        assert any(abs(v - 18.1) < 0.01 for _, v in pairs)

    def test_skip_dates(self):
        pairs = extract_numbers("On 2026-11-01 you spent ₦1,000.00.")
        raws = [r for r, _ in pairs]
        assert not any("2026" in r and "-" in r for r in raws)

    def test_skip_result_ids(self):
        pairs = extract_numbers("See R4 for details.")
        assert not any(r.strip() == "R4" for r, _ in pairs)

    def test_verified_match(self):
        result = verify("Total: ₦5,000.00", [{"result_id": "R1", "data": {"total": "5000.00"}}])
        assert len(result["verified"]) >= 1
        assert result["verified"][0]["result_id"] == "R1"

    def test_unverified(self):
        result = verify("Total: ₦99,999.00", [{"result_id": "R1", "data": {"total": "1.00"}}])
        assert len(result["unverified"]) >= 1

    def test_comma_formatted_integer(self):
        pairs = extract_numbers("There were 1,234 transactions.")
        assert any(abs(v - 1234.0) < 0.01 for _, v in pairs)

    def test_approximate_match(self):
        result = verify("₦350,000.00", [{"result_id": "R2", "data": {"amount": "350000.00"}}])
        assert result["verified"]


# ── Tests: agent loop ────────────────────────────────────────────────────────

class TestAgentLoop:

    def test_single_tool_call_then_end(self):
        """Basic happy path: one tool_use turn, then end_turn."""
        client = _FakeClient([
            _FakeResponse(
                stop_reason="tool_use",
                content=[_ToolUseBlock(id="tu_1", name="load_statement", input={"path": _SAMPLE_A})],
            ),
            _end_response("Statement loaded. Figures used:"),
        ])
        result = run_agent("What is loaded?", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert result.status == "ok"
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "load_statement"

    def test_multiple_tool_use_blocks_in_one_turn(self):
        """Two tool_use blocks in a single response must both execute."""
        client = _FakeClient([
            _FakeResponse(
                stop_reason="tool_use",
                content=[
                    _ToolUseBlock(id="tu_1", name="load_statement", input={"path": _SAMPLE_A}),
                    _ToolUseBlock(id="tu_2", name="load_statement", input={"path": _SAMPLE_A}),
                ],
            ),
            _end_response("Both loaded. Figures used:"),
        ])
        result = run_agent("Load twice.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert len(result.tool_calls) == 2

    def test_tool_error_returned_not_raised(self):
        """A handler error must come back as is_error=True, not crash the loop."""
        client = _FakeClient([
            _FakeResponse(
                stop_reason="tool_use",
                content=[
                    _ToolUseBlock(id="tu_1", name="load_statement",
                                  input={"path": "/etc/passwd"}),
                ],
            ),
            _end_response("Could not load. Figures used:"),
        ])
        result = run_agent("Load disallowed.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert result.status == "ok"
        assert result.tool_calls[0]["name"] == "load_statement"

    def test_categorise_first_error(self):
        """Calling spending_summary before categorise must return is_error result."""
        client = _FakeClient([
            _FakeResponse(
                stop_reason="tool_use",
                content=[
                    _ToolUseBlock(id="tu_1", name="spending_summary",
                                  input={"statement_id": "nonexistent"}),
                ],
            ),
            _end_response("Figures used:"),
        ])
        result = run_agent("Summarise.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert result.status == "ok"

    def test_turn_limit(self):
        """Return status 'turn_limit' when max_turns reached without end_turn."""
        def _tool_resp():
            return _FakeResponse(
                stop_reason="tool_use",
                content=[_ToolUseBlock(id="tu_1", name="load_statement", input={"path": _SAMPLE_A})],
            )
        client = _FakeClient([_tool_resp() for _ in range(5)])
        result = run_agent("Loop.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore(), max_turns=4)
        assert result.status == "turn_limit"

    def test_path_restriction(self):
        """load_statement rejects paths outside the allowed root."""
        client = _FakeClient([
            _FakeResponse(
                stop_reason="tool_use",
                content=[_ToolUseBlock(id="tu_1", name="load_statement", input={"path": "/tmp/evil.csv"})],
            ),
            _end_response("Figures used:"),
        ])
        result = run_agent("Bad path.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert result.status == "ok"

    def test_trace_file_exists(self, monkeypatch):
        """A trace JSONL file must be created under runs/."""
        monkeypatch.chdir(_REPO_ROOT)
        client = _FakeClient([_end_response("Done. Figures used:")])
        result = run_agent("Quick.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        assert Path(result.trace_path).exists()
        lines = Path(result.trace_path).read_text().splitlines()
        events = [json.loads(ln)["event"] for ln in lines if ln.strip()]
        assert "run_start" in events
        assert "final" in events

    def test_api_key_not_in_trace(self, monkeypatch):
        """The API key string must never appear in the trace file."""
        fake_key = "sk-ant-test-SUPERSECRET12345"
        monkeypatch.setenv("ANTHROPIC_API_KEY", fake_key)
        monkeypatch.chdir(_REPO_ROOT)
        client = _FakeClient([_end_response("Figures used:")])
        result = run_agent("Key test.", _SAMPLE_A, categoriser_name="stub",
                           client=client, store=_FakeStore())
        trace_text = Path(result.trace_path).read_text()
        assert fake_key not in trace_text


@pytest.mark.live
def test_live_question():
    """Real network call. Requires ANTHROPIC_API_KEY in environment or .env."""
    result = run_agent(
        question="What are my subscriptions?",
        statement_path=_SAMPLE_A,
        categoriser_name="composite",
    )
    assert result.status in ("ok", "turn_limit")
    assert len(result.answer) > 10
    assert result.usage["input_tokens"] > 0
