"""
src/training/evaluate.py
────────────────────────
SmartSpend AI - evaluates the best checkpoint on the test set.

Run:
  python -m src.training.evaluate --model distilbert
  python -m src.training.evaluate --model bilstm

Outputs:
  checkpoints/eval_report.txt
  checkpoints/confusion_matrix.png
"""

import os
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import CATEGORIES, LABEL2ID, PROCESSED_DIR, BEST_CKPT_DIR, CHECKPOINT_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_predictions(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            preds = model(**batch).logits.argmax(-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())
    return all_labels, all_preds


def plot_cm(labels, preds, path):
    cm   = confusion_matrix(labels, preds)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(14, 11))
    sns.heatmap(norm * 100, annot=True, fmt=".1f",
                xticklabels=CATEGORIES, yticklabels=CATEGORIES,
                cmap="Blues", linewidths=0.4, vmin=0, vmax=100)
    plt.title("SmartSpend AI - Confusion Matrix (%)", fontsize=14, pad=12)
    plt.ylabel("True label"); plt.xlabel("Predicted label")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate(model_type: str):
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    print(f"\n  SmartSpend AI -- Evaluating {model_type.upper()}")
    print(f"  Test rows: {len(test_df):,}  |  Device: {DEVICE}\n")

    if model_type == "distilbert":
        from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
        from src.models.distilbert_model import build_dataset
        tokenizer = DistilBertTokenizerFast.from_pretrained(BEST_CKPT_DIR)
        model     = DistilBertForSequenceClassification.from_pretrained(BEST_CKPT_DIR).to(DEVICE)
        loader    = DataLoader(build_dataset(test_df, tokenizer), batch_size=64)
    else:
        import json
        from src.models.bilstm_model import BiLSTMClassifier, load_vocab, build_dataset
        vocab  = load_vocab(os.path.join(BEST_CKPT_DIR, "vocab.json"))
        model  = BiLSTMClassifier(vocab_size=len(vocab)).to(DEVICE)
        model.load_state_dict(torch.load(os.path.join(BEST_CKPT_DIR, "bilstm.pt"), map_location=DEVICE))
        loader = DataLoader(build_dataset(test_df, vocab), batch_size=64)

    labels, preds = get_predictions(model, loader)

    report = classification_report(labels, preds, target_names=CATEGORIES, digits=3, zero_division=0)
    print(report)

    acc        = sum(l == p for l, p in zip(labels, preds)) / len(labels)
    macro_f1   = f1_score(labels, preds, average="macro",    zero_division=0)
    weighted_f1= f1_score(labels, preds, average="weighted", zero_division=0)
    summary    = f"\nAccuracy: {acc:.4f}  |  Macro F1: {macro_f1:.4f}  |  Weighted F1: {weighted_f1:.4f}\n"
    print(summary)

    per_class = f1_score(labels, preds, average=None, zero_division=0)
    print("Per-class F1 (sorted):")
    for cat, score in sorted(zip(CATEGORIES, per_class), key=lambda x: x[1]):
        bar  = "█" * int(score * 20)
        note = "  <- needs more data" if score < 0.70 else ""
        print(f"  {cat:<15} {score:.3f}  {bar}{note}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    with open(os.path.join(CHECKPOINT_DIR, "eval_report.txt"), "w") as f:
        f.write(f"SmartSpend AI -- {model_type}\n\n{report}{summary}")

    plot_cm(labels, preds, os.path.join(CHECKPOINT_DIR, "confusion_matrix.png"))
    print(f"\n  Saved: checkpoints/eval_report.txt")
    print(f"  Saved: checkpoints/confusion_matrix.png")
    print(f"\nDone. Next: python -m src.training.export_tfjs --model {model_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["distilbert","bilstm"], default="distilbert")
    args = parser.parse_args()
    evaluate(args.model)


if __name__ == "__main__":
    main()
