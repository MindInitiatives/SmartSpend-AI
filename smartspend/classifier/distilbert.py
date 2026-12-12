"""
smartspend/classifier/distilbert.py
────────────────────────────────────
DistilBERT-based categoriser. Lazy-loads the checkpoint on first call.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.config import BEST_CKPT_DIR, ID2LABEL, CONFIDENCE_THRESHOLD
from src.utils.text_cleaner import clean_text
from smartspend.classifier.base import Categoriser, Prediction, Transaction


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DistilBertCategoriser:
    """Runs batched DistilBERT inference; credit transactions bypass the model."""

    def __init__(self, checkpoint: str = BEST_CKPT_DIR) -> None:
        self._checkpoint = checkpoint
        self._model = None
        self._tokenizer = None
        self._device: torch.device | None = None

    # ── lazy load ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import (
            DistilBertForSequenceClassification,
            DistilBertTokenizerFast,
        )
        self._device = _select_device()
        self._tokenizer = DistilBertTokenizerFast.from_pretrained(self._checkpoint)
        self._model = DistilBertForSequenceClassification.from_pretrained(
            self._checkpoint
        )
        self._model.to(self._device)
        self._model.eval()

    # ── public interface ───────────────────────────────────────────────────────

    def categorise(self, transactions: list[Transaction]) -> list[Prediction]:
        """Classify a batch. Credits are returned as Income without model calls."""
        result: list[Prediction | None] = [None] * len(transactions)

        # Credits bypass the model
        debit_indices: list[int] = []
        for i, t in enumerate(transactions):
            if t.direction == "credit":
                result[i] = Prediction(
                    transaction_id=t.id,
                    category="Income",
                    confidence=1.0,
                    source="direction",
                    needs_review=False,
                    top_k=[],
                )
            else:
                debit_indices.append(i)

        if not debit_indices:
            return result  # type: ignore[return-value]

        self._load()

        texts = [clean_text(transactions[i].description) for i in debit_indices]
        enc = self._tokenizer(
            texts,
            max_length=64,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self._model(**enc).logits

        probs = F.softmax(logits, dim=-1).cpu().numpy()

        for list_pos, txn_idx in enumerate(debit_indices):
            prob = probs[list_pos]
            top3 = prob.argsort()[::-1][:3]
            top_k = [(ID2LABEL[int(j)], float(prob[j])) for j in top3]
            category = top_k[0][0]
            confidence = top_k[0][1]
            result[txn_idx] = Prediction(
                transaction_id=transactions[txn_idx].id,
                category=category,
                confidence=confidence,
                source="distilbert",
                needs_review=confidence < CONFIDENCE_THRESHOLD,
                top_k=top_k,
            )

        return result  # type: ignore[return-value]
