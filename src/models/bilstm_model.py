"""
src/models/bilstm_model.py
──────────────────────────
SmartSpend AI - Bidirectional LSTM classifier.
Lighter alternative to DistilBERT: ~10MB, ~2-8ms inference.
"""

import json
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from src.config import NUM_LABELS, BILSTM_CFG, BILSTM_MAX_LEN, BILSTM_MAX_VOCAB, LABEL2ID


def build_vocab(texts: list[str], max_vocab: int = BILSTM_MAX_VOCAB) -> dict[str, int]:
    counter = Counter(w for t in texts for w in t.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
    return vocab


def save_vocab(vocab: dict, path: str):
    with open(path, "w") as f:
        json.dump(vocab, f)


def load_vocab(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


class LSTMDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int],
                 vocab: dict, max_len: int = BILSTM_MAX_LEN):
        self.texts, self.labels, self.vocab, self.max_len = texts, labels, vocab, max_len

    def _encode(self, text: str):
        ids  = [self.vocab.get(w, 1) for w in text.split()[:self.max_len]]
        ids += [0] * (self.max_len - len(ids))
        mask = [1 if i != 0 else 0 for i in ids]
        return ids, mask

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        ids, mask = self._encode(self.texts[idx])
        return {
            "input_ids":      torch.tensor(ids,  dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int,
                 embed_dim:  int   = BILSTM_CFG["embed_dim"],
                 hidden_dim: int   = BILSTM_CFG["hidden_dim"],
                 num_layers: int   = BILSTM_CFG["num_layers"],
                 num_classes:int   = NUM_LABELS,
                 dropout:    float = BILSTM_CFG["dropout"]):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, num_classes),
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        x   = self.embedding(input_ids)
        out, _ = self.lstm(x)
        if attention_mask is not None:
            mask   = attention_mask.unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        else:
            pooled = out.mean(1)
        logits = self.classifier(self.dropout(pooled))
        loss   = None
        if labels is not None:
            loss = nn.CrossEntropyLoss(label_smoothing=BILSTM_CFG.get("label_smoothing", 0.0))(logits, labels)

        class _Out:
            pass
        r = _Out(); r.loss = loss; r.logits = logits
        return r


def build_dataset(df, vocab, max_len=BILSTM_MAX_LEN) -> LSTMDataset:
    return LSTMDataset(df["text"].tolist(), df["label_id"].tolist(), vocab, max_len)
