"""
scripts/diagnose_dedup_loss.py
───────────────────────────────
SmartSpend AI - checks how many rows each category loses to
drop_duplicates() in build_dataset.py, and shows template diversity
for the synthetic generator's thin classes.

This answers: "Gift had 800 raw rows but only 143 after build_dataset —
where did 657 rows go?"

Run:
  python scripts/diagnose_dedup_loss.py
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CATEGORIES, RAW_DIR, MAX_PER_CLASS, THIN_CLASSES, SYNTHETIC_PER_CLASS
from src.utils.text_cleaner import clean_text, is_useful


SOURCES = ["source_huggingface.csv", "source_kaggle.csv", "source_synthetic.csv"]


def load_all() -> pd.DataFrame:
    frames = []
    for f in SOURCES:
        path = os.path.join(RAW_DIR, f)
        if os.path.exists(path):
            frames.append(pd.read_csv(path)[["text", "label"]])
    return pd.concat(frames, ignore_index=True)


def main():
    print("=" * 70)
    print("  SmartSpend AI — Dedup Loss Diagnostic")
    print("=" * 70)

    df = load_all()
    print(f"\n  Raw combined rows: {len(df):,}")

    # Apply the same cleaning build_dataset.py applies
    df["text"] = df["text"].astype(str).apply(clean_text)

    print("\n  Step-by-step row counts for THIN_CLASSES:")
    print(f"  {'Category':<16}{'raw':>10}{'after clean':>14}{'after useful':>14}{'after dedup':>14}{'unique %':>10}")
    print("-" * 78)

    for cat in CATEGORIES:
        sub = df[df["label"] == cat]
        raw_n = len(sub)

        cleaned = sub.copy()
        cleaned_n = len(cleaned)

        useful = cleaned[cleaned["text"].apply(is_useful)]
        useful_n = len(useful)

        deduped = useful.drop_duplicates(subset=["text", "label"])
        dedup_n = len(deduped)

        unique_pct = dedup_n / useful_n * 100 if useful_n else 0
        flag = ""
        if cat in THIN_CLASSES:
            flag = "  ← THIN_CLASS"
            if unique_pct < 50:
                flag += "  ⚠ LOW DIVERSITY"

        print(f"  {cat:<16}{raw_n:>10,}{cleaned_n:>14,}{useful_n:>14,}{dedup_n:>14,}{unique_pct:>9.1f}%{flag}")

    # ── Deep dive on Gift and Charity ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  Deep dive: Gift and Charity unique text samples")
    print("=" * 70)

    for cat in ["Gift", "Charity"]:
        sub = df[df["label"] == cat].copy()
        sub["text"] = sub["text"].apply(clean_text)
        sub = sub[sub["text"].apply(is_useful)]

        unique_texts = sub["text"].value_counts()
        print(f"\n  {cat}: {len(sub):,} rows -> {len(unique_texts):,} unique texts")
        print(f"  Top 10 most repeated:")
        for text, count in unique_texts.head(10).items():
            print(f"    {count:>4}x  \"{text}\"")

        if len(unique_texts) < SYNTHETIC_PER_CLASS * 0.5:
            print(f"\n  ⚠  Only {len(unique_texts)} unique strings from {SYNTHETIC_PER_CLASS} generated.")
            print(f"     The Faker templates for '{cat}' produce too few distinct outputs.")
            print(f"     Fix: add more template variety / more random fields (names, amounts, dates)")
            print(f"     in src/data/source_synthetic.py for category '{cat}'.")

    print()


if __name__ == "__main__":
    main()
