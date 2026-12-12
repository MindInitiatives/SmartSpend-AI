"""
smartspend/classifier/distilbert.py
────────────────────────────────────
DistilBERT-based categoriser. Lazy-loads the checkpoint on first call.

The default checkpoint path is resolved relative to the repo root so
the categoriser works correctly regardless of the current working
directory.  Override with the SMARTSPEND_CHECKPOINT environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from src.config import INFERENCE_BATCH_SIZE, ID2LABEL, CONFIDENCE_THRESHOLD
from src.utils.text_cleaner import clean_text
from smartspend.classifier.base import Prediction, Transaction

# Repo root is two packages above this file (smartspend/classifier/distilbert.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CHECKPOINT = str(
    Path(os.environ.get("SMARTSPEND_CHECKPOINT", ""))
    if os.environ.get("SMARTSPEND_CHECKPOINT")
    else _REPO_ROOT / "checkpoints" / "best"
)


def _select_device() -> Any:
    """Return the best available device; lazy-imports torch."""
    import torch  # noqa: PLC0415
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DistilBertCategoriser:
    """Runs mini-batched DistilBERT inference; credit transactions bypass the model.

    Inference is split into batches of INFERENCE_BATCH_SIZE to avoid
    OOM on large transaction lists.  Output order matches input order.

    torch is imported lazily inside _load() and _forward() so this module
    can be imported on machines that do not have torch installed (e.g. for
    running the rules or stub categoriser only).
    """

    def __init__(self, checkpoint: str = _DEFAULT_CHECKPOINT) -> None:
        self._checkpoint = checkpoint
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None

    # ── lazy load ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import (  # noqa: PLC0415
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

    def _forward(self, texts: list[str]) -> Any:
        """Run one mini-batch through the model; returns (n, 13) float32 array.

        Extracted into its own method so tests can inject a fake implementation
        without touching torch at all.
        """
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415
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
        return F.softmax(logits, dim=-1).cpu().numpy()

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

        # Run inference in mini-batches
        all_probs: list = []
        for start in range(0, len(texts), INFERENCE_BATCH_SIZE):
            batch_texts = texts[start : start + INFERENCE_BATCH_SIZE]
            probs = self._forward(batch_texts)
            all_probs.extend(probs)

        for list_pos, txn_idx in enumerate(debit_indices):
            prob = all_probs[list_pos]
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
