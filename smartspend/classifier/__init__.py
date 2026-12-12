"""
smartspend/classifier/__init__.py
──────────────────────────────────
Factory function for all categoriser implementations.

Override the default via the SMARTSPEND_CATEGORISER environment variable:
  distilbert  — DistilBERT model (requires checkpoints/best/)
  rules       — keyword rules only, no weights
  composite   — DistilBERT primary + rules fallback (default)
  stub        — rules only, alias for tests and weight-free machines
"""

from __future__ import annotations

import os

from smartspend.classifier.base import Categoriser, Prediction, Transaction

_VALID = {"distilbert", "rules", "composite", "stub"}


def get_categoriser(name: str | None = None) -> Categoriser:
    """Return a Categoriser instance for the given *name*.

    If *name* is None, reads ``SMARTSPEND_CATEGORISER``; defaults to
    ``"composite"`` if the variable is unset.

    Raises ``ValueError`` for unknown names.
    """
    if name is None:
        name = os.environ.get("SMARTSPEND_CATEGORISER", "composite")

    if name == "distilbert":
        from smartspend.classifier.distilbert import DistilBertCategoriser
        return DistilBertCategoriser()

    if name == "rules":
        from smartspend.classifier.rules import RulesCategoriser
        return RulesCategoriser()

    if name == "composite":
        from smartspend.classifier.distilbert import DistilBertCategoriser
        from smartspend.classifier.rules import RulesCategoriser
        from smartspend.classifier.composite import CompositeCategoriser
        return CompositeCategoriser(DistilBertCategoriser(), RulesCategoriser())

    if name == "stub":
        from smartspend.classifier.stub import StubCategoriser
        return StubCategoriser()

    raise ValueError(
        f"Unknown categoriser {name!r}. Valid values: {sorted(_VALID)}"
    )
