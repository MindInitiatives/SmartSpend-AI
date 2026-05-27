"""
src/data/build_dataset.py
─────────────────────────
SmartSpend AI — merges all sources, cleans, balances, splits.

Run:  python -m src.data.build_dataset
Output: data/processed/train.csv, val.csv, test.csv, label_stats.csv
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORIES, LABEL2ID,
    RAW_DIR, PROCESSED_DIR,
    MAX_PER_CLASS, MIN_PER_CLASS,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
)
from src.utils.text_cleaner import clean_text, is_useful


def _load(filename: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        print(f"  ⚠  Not found: {path} — skipping")
        return pd.DataFrame(columns=["text", "label"])
    df = pd.read_csv(path)[["text", "label"]]
    print(f"  ✓  {filename}: {len(df):,} rows")
    return df


def _distribution(df: pd.DataFrame, title: str):
    counts = df["label"].value_counts()
    total  = len(df)
    print(f"\n  {title} ({total:,} rows):")
    for label in CATEGORIES:
        n   = counts.get(label, 0)
        pct = n / total * 100 if total else 0
        bar = "█" * int(pct / 2)
        low = "  ← LOW" if n < MIN_PER_CLASS else ""
        print(f"    {label:<15} {n:>5,}  {pct:4.1f}%  {bar}{low}")


def build():
    print("=" * 55)
    print("  SmartSpend AI — Building dataset")
    print("=" * 55)

    print("\n── Loading sources ──────────────────────────────────────")
    frames = [
        _load("source_huggingface.csv"),
        _load("source_kaggle.csv"),
        _load("source_synthetic.csv"),
    ]
    combined = pd.concat(frames, ignore_index=True)
    print(f"\n  Combined: {len(combined):,} rows")

    print("\n── Cleaning ─────────────────────────────────────────────")
    combined["text"] = combined["text"].apply(clean_text)
    before = len(combined)
    combined = combined[combined["text"].apply(is_useful)].copy()
    print(f"  Noise filter : {before:,} → {len(combined):,}")

    before = len(combined)
    combined = combined.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    print(f"  Deduplicate  : {before:,} → {len(combined):,}")

    before = len(combined)
    combined = combined[combined["label"].isin(CATEGORIES)].reset_index(drop=True)
    print(f"  Label filter : {before:,} → {len(combined):,}")

    combined["label_id"] = combined["label"].map(LABEL2ID)
    _distribution(combined, "Before capping")

    print(f"\n── Capping at {MAX_PER_CLASS:,} per class ─────────────────────")
    frames = []
    for label in CATEGORIES:
        sub = combined[combined["label"] == label]
        if len(sub) > MAX_PER_CLASS:
            sub = sub.sample(MAX_PER_CLASS, random_state=42)
        frames.append(sub)
    combined = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=42)
    _distribution(combined, "After capping")

    counts = combined["label"].value_counts()
    thin   = [l for l in CATEGORIES if counts.get(l, 0) < MIN_PER_CLASS]
    if thin:
        print(f"\n  ⚠  Thin classes: {thin}")
        print(f"     Increase SYNTHETIC_PER_CLASS in config.py and rerun.")

    print("\n── Splitting 70 / 15 / 15 ───────────────────────────────")
    train_val, test = train_test_split(
        combined, test_size=TEST_RATIO, stratify=combined["label"], random_state=42)
    val_frac = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val["label"], random_state=42)

    train = train.reset_index(drop=True)
    val   = val.reset_index(drop=True)
    test  = test.reset_index(drop=True)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val.to_csv(  os.path.join(PROCESSED_DIR, "val.csv"),   index=False)
    test.to_csv( os.path.join(PROCESSED_DIR, "test.csv"),  index=False)

    stats = pd.DataFrame({
        "category": CATEGORIES,
        "train":    [len(train[train["label"] == l]) for l in CATEGORIES],
        "val":      [len(val[val["label"] == l])     for l in CATEGORIES],
        "test":     [len(test[test["label"] == l])   for l in CATEGORIES],
    })
    stats["total"] = stats[["train", "val", "test"]].sum(axis=1)
    stats.to_csv(os.path.join(PROCESSED_DIR, "label_stats.csv"), index=False)

    print(f"\n── Saved ────────────────────────────────────────────────")
    print(f"  data/processed/train.csv   {len(train):,} rows")
    print(f"  data/processed/val.csv     {len(val):,} rows")
    print(f"  data/processed/test.csv    {len(test):,} rows")
    print(f"  data/processed/label_stats.csv")
    print(f"\n✅  Done. Next: python -m src.training.train --model distilbert")


if __name__ == "__main__":
    build()
