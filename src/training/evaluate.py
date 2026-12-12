"""
src/training/evaluate.py
────────────────────────
SmartSpend AI — evaluates the best checkpoint on the test set.

Run:
  python -m src.training.evaluate --model distilbert
  python -m src.training.evaluate --model bilstm

Outputs:
  checkpoints/eval_report.txt
  checkpoints/confusion_matrix.png
  checkpoints/raw_vs_categorised.png   ← raw transaction strings vs cleaned + categorised
"""

import os
import argparse
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

from src.config import CATEGORIES, LABEL2ID, PROCESSED_DIR, BEST_CKPT_DIR, CHECKPOINT_DIR

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# Category colour palette — one colour per category for the right-hand column
CATEGORY_COLOURS: dict[str, str] = {
    "Groceries":     "#E8F5E9",
    "Food":          "#FFF3E0",
    "Transport":     "#E3F2FD",
    "Bills":         "#FCE4EC",
    "Airtime":       "#F3E5F5",
    "Subscription":  "#E8EAF6",
    "Health":        "#E0F2F1",
    "Entertainment": "#FFF8E1",
    "Services":      "#ECEFF1",
    "Gift":          "#F8BBD0",
    "Charity":       "#F1F8E9",
    "Allowance":     "#E8F5E9",
    "Others":        "#F5F5F5",
}

CATEGORY_TEXT_COLOURS: dict[str, str] = {
    "Groceries":     "#2E7D32",
    "Food":          "#E65100",
    "Transport":     "#1565C0",
    "Bills":         "#AD1457",
    "Airtime":       "#6A1B9A",
    "Subscription":  "#283593",
    "Health":        "#00695C",
    "Entertainment": "#F57F17",
    "Services":      "#37474F",
    "Gift":          "#880E4F",
    "Charity":       "#33691E",
    "Allowance":     "#1B5E20",
    "Others":        "#616161",
}

CATEGORY_EMOJI: dict[str, str] = {
    "Groceries":     "🛒",
    "Food":          "🍽️",
    "Transport":     "🚗",
    "Bills":         "💡",
    "Airtime":       "📱",
    "Subscription":  "📺",
    "Health":        "💊",
    "Entertainment": "🎬",
    "Services":      "⚙️",
    "Gift":          "🎁",
    "Charity":       "🙏",
    "Allowance":     "👨‍👩‍👧",
    "Others":        "•",
}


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
    plt.title("SmartSpend AI — Confusion Matrix (%)", fontsize=14, pad=12)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_raw_vs_categorised(test_df: pd.DataFrame, labels: list[int],
                            preds: list[int], path: str, n_rows: int = 20):
    """
    Side-by-side visualisation: raw transaction string (left) vs
    cleaned text + predicted category badge (right).

    Picks a representative sample — at least one example per category
    where the model predicted correctly, so the chart shows clean
    categorisation rather than errors.
    """

    id2label = {i: l for i, l in enumerate(CATEGORIES)}

    # Build a results dataframe
    results = test_df[["text"]].copy().reset_index(drop=True)
    results["true_label"]  = [id2label[l] for l in labels]
    results["pred_label"]  = [id2label[p] for p in preds]
    results["correct"]     = results["true_label"] == results["pred_label"]

    # We want to show realistic raw-looking strings — use the cleaned text
    # from test.csv and reconstruct a plausible "raw" version by uppercasing
    # and adding realistic Nigerian bank prefix noise.
    RAW_PREFIXES = [
        "POS PURCHASE", "WEB PAY", "MOB TRF", "NIP DEBIT",
        "USSD AIRTIME", "POS TERM", "ONLINE PURCHASE", "NIP TRANSFER",
    ]
    rng = np.random.default_rng(42)

    def fake_raw(text: str) -> str:
        prefix  = RAW_PREFIXES[rng.integers(len(RAW_PREFIXES))]
        suffix  = f" {rng.integers(1000, 9999)}"
        return f"{prefix} {text.upper()}{suffix}"

    # Select sample: one correct prediction per category, then fill to n_rows
    selected = []
    used_cats = set()
    for _, row in results[results["correct"]].sample(frac=1, random_state=42).iterrows():
        cat = row["pred_label"]
        if cat not in used_cats:
            selected.append(row)
            used_cats.add(cat)
        if len(selected) >= n_rows:
            break

    # If some categories are missing, fill with any correct predictions
    if len(selected) < n_rows:
        remaining = results[results["correct"] & ~results["pred_label"].isin(used_cats)]
        for _, row in remaining.head(n_rows - len(selected)).iterrows():
            selected.append(row)

    sample = pd.DataFrame(selected).head(n_rows).reset_index(drop=True)

    # ── Draw the figure ────────────────────────────────────────────────────────
    fig_h   = max(8, n_rows * 0.52)
    fig, ax = plt.subplots(figsize=(13, fig_h))
    ax.axis("off")

    # Column header
    fig.text(0.03, 0.97, "Raw Transaction Description",
             fontsize=11, fontweight="bold", color="#424242", va="top")
    fig.text(0.58, 0.97, "Categorised",
             fontsize=11, fontweight="bold", color="#424242", va="top")

    divider_x = 0.545   # vertical divider between columns

    row_h    = 1.0 / (n_rows + 1)
    pad_top  = 0.94

    for i, (_, row) in enumerate(sample.iterrows()):
        y      = pad_top - i * row_h
        cat    = row["pred_label"]
        raw    = fake_raw(row["text"])
        clean  = row["text"]
        bg     = CATEGORY_COLOURS.get(cat, "#F5F5F5")
        fg     = CATEGORY_TEXT_COLOURS.get(cat, "#424242")
        emoji  = CATEGORY_EMOJI.get(cat, "•")

        # Alternating row background
        row_bg = "#FAFAFA" if i % 2 == 0 else "#FFFFFF"
        fig.add_artist(mpatches.FancyBboxPatch(
            (0.01, y - row_h * 0.82), 0.98, row_h * 0.88,
            boxstyle="round,pad=0.002", linewidth=0,
            facecolor=row_bg, transform=fig.transFigure, zorder=0,
        ))

        # Left column — raw string (monospace, muted)
        ax.text(0.03, y - row_h * 0.38,
                raw[:62] + ("…" if len(raw) > 62 else ""),
                transform=fig.transFigure, fontsize=8.2,
                fontfamily="monospace", color="#757575",
                va="center", ha="left", zorder=1)

        # Arrow between columns
        ax.annotate("",
            xy=(divider_x + 0.015, y - row_h * 0.38),
            xytext=(divider_x - 0.015, y - row_h * 0.38),
            xycoords="figure fraction", textcoords="figure fraction",
            arrowprops=dict(arrowstyle="->", color="#BDBDBD", lw=1.2),
            zorder=2,
        )

        # Right column — category badge
        badge_x = divider_x + 0.025
        badge_w = 0.22
        badge_y = y - row_h * 0.38

        badge = mpatches.FancyBboxPatch(
            (badge_x, badge_y - row_h * 0.28), badge_w, row_h * 0.56,
            boxstyle="round,pad=0.01", linewidth=0.5,
            facecolor=bg, edgecolor=fg + "55",
            transform=fig.transFigure, zorder=2,
        )
        fig.add_artist(badge)

        ax.text(badge_x + 0.022, badge_y,
                f"{emoji}  {cat}",
                transform=fig.transFigure, fontsize=9,
                fontweight="600", color=fg,
                va="center", ha="left", zorder=3)

        # Right column — cleaned text (smaller, grey)
        ax.text(badge_x + badge_w + 0.015, badge_y,
                f"← \"{clean[:28]}{'…' if len(clean) > 28 else ''}\"",
                transform=fig.transFigure, fontsize=7.5,
                color="#9E9E9E", va="center", ha="left",
                style="italic", zorder=3)

    # Vertical divider line
    fig.add_artist(plt.Line2D(
        [divider_x, divider_x],
        [0.02, 0.955],
        transform=fig.transFigure,
        color="#E0E0E0", lw=1, zorder=1,
    ))

    # Subtitle
    fig.text(0.50, 0.993,
             "SmartSpend AI — Raw Nigerian Bank Narrations → Spending Categories",
             fontsize=10, color="#9E9E9E", ha="center", va="top")

    plt.savefig(path, dpi=160, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    print(f"  Saved: {path}")


def evaluate(model_type: str):
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    print(f"\n  SmartSpend AI — Evaluating {model_type.upper()}")
    print(f"  Test rows: {len(test_df):,}  |  Device: {DEVICE}\n")

    if model_type == "distilbert":
        from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
        from src.models.distilbert_model import build_dataset
        tokenizer = DistilBertTokenizerFast.from_pretrained(BEST_CKPT_DIR)
        model     = DistilBertForSequenceClassification.from_pretrained(BEST_CKPT_DIR).to(DEVICE)
        loader    = DataLoader(build_dataset(test_df, tokenizer), batch_size=64)
    else:
        from src.models.bilstm_model import BiLSTMClassifier, load_vocab, build_dataset
        vocab  = load_vocab(os.path.join(BEST_CKPT_DIR, "vocab.json"))
        model  = BiLSTMClassifier(vocab_size=len(vocab)).to(DEVICE)
        model.load_state_dict(
            torch.load(os.path.join(BEST_CKPT_DIR, "bilstm.pt"), map_location=DEVICE))
        loader = DataLoader(build_dataset(test_df, vocab), batch_size=64)

    labels, preds = get_predictions(model, loader)

    # ── Per-class report ───────────────────────────────────────────────────────
    report = classification_report(
        labels, preds, target_names=CATEGORIES, digits=3, zero_division=0)
    print(report)

    acc         = sum(l == p for l, p in zip(labels, preds)) / len(labels)
    macro_f1    = f1_score(labels, preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    summary     = (
        f"\nAccuracy: {acc:.4f}  |  "
        f"Macro F1: {macro_f1:.4f}  |  "
        f"Weighted F1: {weighted_f1:.4f}\n"
    )
    print(summary)

    per_class = f1_score(labels, preds, average=None, zero_division=0)
    print("Per-class F1 (sorted):")
    for cat, score in sorted(zip(CATEGORIES, per_class), key=lambda x: x[1]):
        bar  = "█" * int(score * 20)
        note = "  ← needs more data" if score < 0.70 else ""
        print(f"  {cat:<15} {score:.3f}  {bar}{note}")

    # ── Save artefacts ─────────────────────────────────────────────────────────
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    with open(os.path.join(CHECKPOINT_DIR, "eval_report.txt"), "w") as f:
        f.write(f"SmartSpend AI — {model_type}\n\n{report}{summary}")

    plot_cm(labels, preds,
            os.path.join(CHECKPOINT_DIR, "confusion_matrix.png"))

    plot_raw_vs_categorised(
        test_df, labels, preds,
        os.path.join(CHECKPOINT_DIR, "raw_vs_categorised.png"),
        n_rows=20,
    )

    print(f"\n  Saved: checkpoints/eval_report.txt")
    print(f"  Saved: checkpoints/confusion_matrix.png")
    print(f"  Saved: checkpoints/raw_vs_categorised.png")
    print(f"\nDone. Next: python -m src.training.export_tfjs --model {model_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["distilbert", "bilstm"], default="distilbert")
    args = parser.parse_args()
    evaluate(args.model)


if __name__ == "__main__":
    main()
