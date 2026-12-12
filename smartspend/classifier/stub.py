"""
smartspend/classifier/stub.py
──────────────────────────────
Stub categoriser — rules only, no model weights.
Safe for tests and machines that do not have checkpoints/best/.
"""

from __future__ import annotations

from smartspend.classifier.rules import RulesCategoriser


class StubCategoriser(RulesCategoriser):
    """Drop-in RulesCategoriser with no ML dependency. Use in tests."""
