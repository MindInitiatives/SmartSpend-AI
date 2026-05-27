"""
src/models/distilbert_model.py
──────────────────────────────
SmartSpend AI - DistilBERT sequence classifier and its Dataset class.
"""

import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from src.config import DISTILBERT_BASE, NUM_LABELS, LABEL2ID, ID2LABEL, MAX_LEN


class TransactionDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int],
                 tokenizer: DistilBertTokenizerFast, max_len: int = MAX_LEN):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.texts     = texts
        self.labels    = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx], truncation=True,
            padding="max_length", max_length=self.max_len, return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_tokenizer(checkpoint: str = DISTILBERT_BASE) -> DistilBertTokenizerFast:
    return DistilBertTokenizerFast.from_pretrained(checkpoint)


def load_model(checkpoint: str = DISTILBERT_BASE) -> DistilBertForSequenceClassification:
    return DistilBertForSequenceClassification.from_pretrained(
        checkpoint, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID,
    )


def build_dataset(df, tokenizer, max_len: int = MAX_LEN) -> TransactionDataset:
    return TransactionDataset(
        texts=df["text"].tolist(), labels=df["label_id"].tolist(),
        tokenizer=tokenizer, max_len=max_len,
    )
