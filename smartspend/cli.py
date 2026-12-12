"""
smartspend/cli.py
──────────────────
Command-line entry point.

Usage:
    python -m smartspend.cli ask \
        --statement evals/statements/sample_a_ng_bank_style.csv \
        [--categoriser composite|rules|stub] \
        "What are my subscriptions?"
"""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_ask(args: argparse.Namespace) -> None:
    from smartspend.agent.loop import run_agent

    result = run_agent(
        question=args.question,
        statement_path=args.statement,
        categoriser_name=args.categoriser,
    )

    print("\n── Answer ──────────────────────────────────────────────────────────")
    print(result.answer)

    print("\n── Figures check ───────────────────────────────────────────────────")
    verified = result.figures_check.get("verified", [])
    unverified = result.figures_check.get("unverified", [])
    if verified:
        print(f"  Verified ({len(verified)}):")
        for v in verified:
            print(f"    {v['raw']:>20}  →  R{v['result_id'] or '?'}")
    if unverified:
        print(f"  Unverified ({len(unverified)}):")
        for v in unverified:
            print(f"    {v['raw']:>20}  ← NOT found in tool results")
    if not verified and not unverified:
        print("  (no figures found in answer)")

    print("\n── Token usage ─────────────────────────────────────────────────────")
    u = result.usage
    print(f"  Input:  {u.get('input_tokens', 0):,}")
    print(f"  Output: {u.get('output_tokens', 0):,}")

    print(f"\n── Trace ───────────────────────────────────────────────────────────")
    print(f"  {result.trace_path}")
    print()

    if result.status != "ok":
        print(f"[status: {result.status}]", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="smartspend")
    sub = parser.add_subparsers(dest="command")

    ask_p = sub.add_parser("ask", help="Ask a question about a statement.")
    ask_p.add_argument("--statement", required=True, help="Path to the CSV statement file.")
    ask_p.add_argument(
        "--categoriser",
        default="composite",
        choices=["distilbert", "composite", "rules", "stub"],
        help="Categoriser backend (default: composite).",
    )
    ask_p.add_argument("question", help="Question to ask.")

    args = parser.parse_args()
    if args.command == "ask":
        _cmd_ask(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
