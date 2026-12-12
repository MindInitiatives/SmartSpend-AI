"""
scripts/diagnose_label_sources.py
──────────────────────────────────
SmartSpend AI - diagnostic: shows how many rows EACH source contributes
to EACH category, before capping/splitting.

Run:
  python scripts/diagnose_label_sources.py

Reads:
  data/raw/source_huggingface.csv
  data/raw/source_kaggle.csv
  data/raw/source_synthetic.csv

(Run the data pipeline first if these don't exist yet:
  bash scripts/run_pipeline.sh)
"""

import os
import pandas as pd

from src.config import CATEGORIES, RAW_DIR


SOURCES = {
    "huggingface": "source_huggingface.csv",
    "kaggle":      "source_kaggle.csv",
    "synthetic":   "source_synthetic.csv",
}


def load_source(name: str, filename: str) -> pd.Series | None:
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        print(f"  ⚠  {filename} not found — skipping")
        return None
    df = pd.read_csv(path)
    if "label" not in df.columns:
        print(f"  ⚠  {filename} has no 'label' column — skipping")
        return None
    return df["label"].value_counts()


def main():
    print("=" * 70)
    print("  SmartSpend AI — Label Source Diagnostic")
    print("=" * 70)

    counts = {}
    totals = {}

    for name, filename in SOURCES.items():
        print(f"\nLoading {filename}...")
        counts[name] = load_source(name, filename)
        if counts[name] is not None:
            totals[name] = counts[name].sum()
            print(f"  Total rows: {totals[name]:,}")

    # Build comparison table
    print("\n" + "=" * 70)
    print(f"  {'Category':<16}" + "".join(f"{name:>14}" for name in SOURCES) + f"{'TOTAL':>10}")
    print("-" * 70)

    grand_total_by_cat = {}
    for cat in CATEGORIES:
        row_vals = []
        total = 0
        for name in SOURCES:
            c = counts.get(name)
            n = int(c.get(cat, 0)) if c is not None else 0
            row_vals.append(n)
            total += n
        grand_total_by_cat[cat] = total

        flag = ""
        if total == 0:
            flag = "  ← NO DATA AT ALL"
        elif total < 500:
            flag = "  ← THIN"

        print(f"  {cat:<16}" + "".join(f"{v:>14,}" for v in row_vals) + f"{total:>10,}{flag}")

    print("-" * 70)
    grand_total = sum(grand_total_by_cat.values())
    print(f"  {'TOTAL':<16}" + "".join(f"{totals.get(name, 0):>14,}" for name in SOURCES) + f"{grand_total:>10,}")

    # Highlight categories where one source dominates
    print("\n" + "=" * 70)
    print("  Source dominance per category")
    print("=" * 70)
    for cat in CATEGORIES:
        total = grand_total_by_cat[cat]
        if total == 0:
            continue
        dominant = None
        dominant_pct = 0
        for name in SOURCES:
            c = counts.get(name)
            n = int(c.get(cat, 0)) if c is not None else 0
            pct = n / total * 100 if total else 0
            if pct > dominant_pct:
                dominant_pct = pct
                dominant = name
        marker = "  ← single-source dependent" if dominant_pct > 90 else ""
        print(f"  {cat:<16} {dominant:<12} {dominant_pct:5.1f}%{marker}")

    print("\n" + "=" * 70)
    print("  Diagnosis")
    print("=" * 70)

    thin_cats = [c for c, t in grand_total_by_cat.items() if t < 500]
    zero_cats = [c for c, t in grand_total_by_cat.items() if t == 0]

    if zero_cats:
        print(f"\n  ✗ Categories with ZERO rows from any source:")
        for c in zero_cats:
            print(f"      {c}")
        print(f"    These categories cannot be learned at all.")
        print(f"    Action: add synthetic templates for these in source_synthetic.py")

    if thin_cats:
        print(f"\n  ⚠  Categories with < 500 total rows:")
        for c in thin_cats:
            print(f"      {c}: {grand_total_by_cat[c]:,} rows")
        print(f"    Action: increase SYNTHETIC_PER_CLASS, add more template variety,")
        print(f"    and/or check whether label_mapper.py / keyword rules for these")
        print(f"    categories are too narrow to match real-world text.")

    print()


if __name__ == "__main__":
    main()
