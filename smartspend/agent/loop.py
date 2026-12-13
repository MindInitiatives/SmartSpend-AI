"""
smartspend/agent/loop.py
─────────────────────────
Hand-written agentic tool loop using the Anthropic Messages API.

No LangChain or other framework is used.  The loop:
  1. Sends a message.
  2. If stop_reason == "tool_use", runs every tool_use block in the response,
     appends all tool_result blocks in one user message, and repeats.
  3. Stops on "end_turn" or when max_turns is reached.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from smartspend.agent.prompts import SYSTEM_PROMPT
from smartspend.agent.tools import TOOL_DEFINITIONS, ToolRegistry
from smartspend.agent.verify import verify
from smartspend.agent.trace import Tracer

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class AgentResult:
    status: str                      # "ok" | "turn_limit" | "error"
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    figures_check: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    trace_path: str = ""


def _make_client():
    """Create an Anthropic client, loading .env if present."""
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=_REPO_ROOT / ".env")
    import anthropic
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    return anthropic.Anthropic(api_key=api_key)


def _check_model(client: Any, model: str) -> list[str]:
    """Return all available model ids; raises if model not found."""
    page = client.models.list()
    ids = [m.id for m in page]
    if model not in ids:
        raise ValueError(
            f"Model {model!r} not found for this API key.  "
            f"Available models: {ids}"
        )
    return ids


def run_agent(
    question: str,
    statement_path: str,
    categoriser_name: str = "composite",
    max_turns: int = 12,
    *,
    client: Any = None,
    store: Any = None,
) -> AgentResult:
    """
    Run the SmartSpend agent for a single question.

    Parameters
    ----------
    question:
        Natural-language question about the statement.
    statement_path:
        Path to the CSV bank statement.  Passed to the model in the first
        user message; the model must call load_statement itself.
    categoriser_name:
        One of "distilbert", "composite", "rules", "stub".
    max_turns:
        Maximum LLM turns before returning status "turn_limit".
    client:
        Optional pre-built Anthropic client (for testing).
    store:
        Optional pre-built Store instance (for testing).
    """
    model = os.environ.get("SMARTSPEND_MODEL", "claude-sonnet-5-5")

    if client is None:
        client = _make_client()
        # Verify the model exists for this key
        _check_model(client, model)

    if store is None:
        from smartspend.store.db import SmartSpendStore as Store
        store = Store()

    registry = ToolRegistry(store, categoriser_name)
    tracer = Tracer(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    tracer.run_start(question=question, model=model, categoriser=categoriser_name)

    messages: list[dict] = [
        {
            "role": "user",
            "content": (
                f"Statement file: {statement_path}\n\n{question}"
            ),
        }
    ]

    answer = ""
    all_tool_calls: list[dict] = []
    all_tool_results: list[dict] = []
    total_input_tokens = 0
    total_output_tokens = 0
    status = "ok"
    turns = 0

    while turns < max_turns:
        turns += 1
        response = client.messages.create(
            model=model,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
            max_tokens=4096,
        )
        tracer.llm_response(response)

        total_input_tokens += getattr(response.usage, "input_tokens", 0)
        total_output_tokens += getattr(response.usage, "output_tokens", 0)

        if response.stop_reason == "end_turn":
            # Collect the final text answer
            for block in response.content:
                if hasattr(block, "type") and block.type == "text":
                    answer = block.text
            break

        if response.stop_reason == "tool_use":
            # Append the assistant turn
            assistant_content = []
            for block in response.content:
                if hasattr(block, "type"):
                    if block.type == "text":
                        assistant_content.append({"type": "text", "text": block.text})
                    elif block.type == "tool_use":
                        assistant_content.append({
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.input,
                        })
            messages.append({"role": "assistant", "content": assistant_content})

            # Execute every tool_use block
            tool_result_blocks = []
            for block in response.content:
                if not (hasattr(block, "type") and block.type == "tool_use"):
                    continue

                tracer.tool_call(block.name, block.input)
                all_tool_calls.append({"name": block.name, "input": block.input})

                t0 = time.monotonic()
                result = registry.execute(block.name, block.input)
                duration_ms = (time.monotonic() - t0) * 1000

                tracer.tool_result(result, duration_ms=round(duration_ms, 1))
                all_tool_results.append(result)

                tool_result_blocks.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result.get("data", "")),
                    "is_error": result.get("is_error", False),
                })

            messages.append({"role": "user", "content": tool_result_blocks})
            continue

        # Unexpected stop reason
        for block in response.content:
            if hasattr(block, "type") and block.type == "text":
                answer = block.text
        break

    else:
        status = "turn_limit"
        # Grab whatever text is in the last assistant message if any
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "text":
                        answer = block.get("text", "")
                    elif hasattr(block, "type") and block.type == "text":
                        answer = block.text
                break

    figures_check = verify(answer, all_tool_results)
    tracer.verify_event(figures_check)
    tracer.final(status=status, answer=answer, figures_check=figures_check)

    return AgentResult(
        status=status,
        answer=answer,
        tool_calls=all_tool_calls,
        figures_check=figures_check,
        usage={
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        },
        trace_path=tracer.path,
    )
