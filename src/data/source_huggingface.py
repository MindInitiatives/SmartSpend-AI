"""
src/data/source_huggingface.py
──────────────────────────────
SmartSpend AI - loads Electric Sheep Africa Nigerian retail banking dataset.
Output: data/raw/source_huggingface.csv
"""

import os
import pandas as pd
from datasets import load_dataset

from src.config import HUGGINGFACE_DATASET, RAW_DIR
from src.utils.text_cleaner import clean_text, is_useful
from src.utils.label_mapper import map_row


def _build_text(row: dict) -> str:
    merchant = str(row.get("merchant_name", "")).strip()
    channel  = str(row.get("channel", "")).strip()
    parts = []
    if merchant and merchant.lower() not in ("nan", ""):
        parts.append(merchant.lower())
    if channel and channel.lower() not in ("nan", ""):
        parts.append(channel.lower())
    return " ".join(parts).strip()


def load(pilot: bool = True) -> pd.DataFrame:
    print(f"  Loading HuggingFace dataset: {HUGGINGFACE_DATASET}")
    ds = load_dataset(HUGGINGFACE_DATASET, split="train")
    df = ds.to_pandas()
    print(f"  Loaded {len(df):,} rows")

    df["text"]  = df.apply(_build_text, axis=1).apply(clean_text)
    df["label"] = df.apply(lambda r: map_row(
        mcc      = str(r.get("merchant_category_code", "")),
        merchant = str(r.get("merchant_name", "")),
        channel  = str(r.get("channel", "")),
    ), axis=1)

    before = len(df)
    df = df[df["text"].apply(is_useful)].copy()
    print(f"  After filtering: {len(df):,} rows ({before - len(df):,} dropped)")
    print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")
    return df[["text", "label"]].reset_index(drop=True)


def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    df = load()
    out = os.path.join(RAW_DIR, "source_huggingface.csv")
    df.to_csv(out, index=False)
    print(f"\n  Saved → {out}")


if __name__ == "__main__":
    run()
