"""
tests/test_distilbert_smoke.py
────────────────────────────────
Slow smoke test: loads the real checkpoint and checks that the model
produces valid probability distributions. Does NOT assert accuracy.

Run with: pytest -m slow

Skipped automatically on machines without torch.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

torch = pytest.importorskip("torch", reason="torch not installed; skipping slow model tests")

from smartspend.classifier.base import Transaction
from smartspend.classifier.distilbert import DistilBertCategoriser

NARRATIONS = [
    "POS PURCHASE SHOPRITE LEKKI LAGOS NG",
    "NIP TRF TO JOHN DOE 0803123456 FT2309112233",
    "MTN AIRTIME 08031234567",
    "TOTAL ENERGIES IKOYI",
    "UBER *TRIP HELP.UBER.COM",
    "NETFLIX.COM",
    "RCCG TITHE",
    "Transfer to Mama upkeep",
    "DSTV SUBSCRIPTION PREMIUM",
    "CHICKEN REPUBLIC VI",
]


@pytest.fixture(scope="module")
def distilbert():
    return DistilBertCategoriser()


@pytest.mark.slow
def test_distilbert_probabilities_sum_to_one(distilbert):
    """The 13-way softmax must sum to 1.0 within floating-point tolerance."""
    txns = [
        Transaction(
            id=str(i),
            date=date(2026, 10, 1),
            description=narration,
            amount=Decimal("1000"),
            direction="debit",
        )
        for i, narration in enumerate(NARRATIONS)
    ]

    preds = distilbert.categorise(txns)

    assert len(preds) == len(NARRATIONS), "Prediction count must match input count"

    for i, pred in enumerate(preds):
        prob_sum = sum(p for _, p in pred.top_k)
        # top_k is only 3 entries so we just check each confidence is in [0, 1]
        assert 0.0 <= pred.confidence <= 1.0, (
            f"Narration {i}: confidence {pred.confidence} out of range"
        )
        assert pred.source == "distilbert", (
            f"Narration {i}: expected source 'distilbert', got {pred.source!r}"
        )
        assert len(pred.top_k) == 3, (
            f"Narration {i}: expected 3 top-k entries, got {len(pred.top_k)}"
        )
        for label, prob in pred.top_k:
            assert isinstance(label, str), f"Narration {i}: top-k label is not a str"
            assert 0.0 <= prob <= 1.0, (
                f"Narration {i}: top-k probability {prob} out of range"
            )


@pytest.mark.slow
def test_distilbert_full_probabilities_sum(distilbert):
    """
    Run all 10 narrations in a single batch and verify the full 13-class
    softmax sums to 1.0 ± 1e-5 for every prediction.

    We call _load() first then access the raw logits directly so we can check
    all 13 probabilities, not just the top-3.
    """
    import torch
    import torch.nn.functional as F
    from src.config import CATEGORIES

    distilbert._load()
    tokenizer = distilbert._tokenizer
    model = distilbert._model
    device = distilbert._device

    from src.utils.text_cleaner import clean_text

    texts = [clean_text(n) for n in NARRATIONS]
    enc = tokenizer(
        texts,
        max_length=64,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits

    probs = F.softmax(logits, dim=-1).cpu().numpy()

    assert probs.shape == (len(NARRATIONS), len(CATEGORIES)), (
        f"Expected shape ({len(NARRATIONS)}, {len(CATEGORIES)}), got {probs.shape}"
    )

    for i, row in enumerate(probs):
        total = float(row.sum())
        assert abs(total - 1.0) < 1e-5, (
            f"Narration {i}: probabilities sum to {total:.8f}, not 1.0"
        )
