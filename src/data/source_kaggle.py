"""
src/data/source_kaggle.py
─────────────────────────
SmartSpend AI - loads the kennedyikeka Synthetic Nigerian Mobile Money
Transactions dataset from Kaggle, downloading it automatically if not present.

Confirmed columns:
  amount        Transaction amount (Naira)
  balance       Account balance after transaction
  time          Timestamp
  holder        Account holder name / ID
  holder_bvn    Holder Bank Verification Number
  holder_bank   Holder's bank (GTBank, OPay, Kuda, etc.)
  related       Counterparty name / ID   <- primary text signal
  related_bvn   Counterparty BVN
  related_bank  Counterparty bank        <- secondary signal
  state         Nigerian state

Training text  ->  related + related_bank + holder_bank + amount_band
Label          ->  keyword match on related -> bank hint -> amount fallback

Output: data/raw/source_kaggle.csv
"""

import os
import re
import glob
import random
import subprocess
import sys
import pandas as pd

from src.config import KAGGLE_DIR, RAW_DIR
from src.utils.text_cleaner import clean_text, is_useful

random.seed(42)

DATASET_SLUG = "kennedyikeka/synthetic-nigerian-mobile-money-transactions"


# ── Auto-download ─────────────────────────────────────────────────────────────

def _ensure_kaggle_installed() -> bool:
    """Install kaggle CLI if it isn't already available."""
    try:
        import kaggle  # noqa: F401 - just checking it's importable
        return True
    except ImportError:
        pass

    print("  kaggle package not found - installing...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "kaggle", "-q"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"  ✗ Failed to install kaggle:\n{result.stderr}")
        return False

    print("  ✓ kaggle installed")
    return True


def _check_kaggle_credentials() -> bool:
    """
    Kaggle API requires ~/.kaggle/kaggle.json with your API key.
    Returns True if the file exists, False with a clear message otherwise.
    """
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(kaggle_json):
        return True

    # Also check KAGGLE_USERNAME + KAGGLE_KEY environment variables
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    print("\n  ✗ Kaggle credentials not found.")
    print("  To set them up:")
    print("    1. Go to https://www.kaggle.com/settings")
    print("    2. Scroll to 'API' -> click 'Create New Token'")
    print("    3. This downloads kaggle.json - move it to ~/.kaggle/kaggle.json")
    print("       mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json")
    print("       chmod 600 ~/.kaggle/kaggle.json")
    print("\n  Alternatively set environment variables:")
    print("    export KAGGLE_USERNAME=your_username")
    print("    export KAGGLE_KEY=your_api_key")
    return False


def _download_kaggle_dataset():
    """Download the dataset using the Kaggle CLI, with clear progress output."""
    print(f"\n  Dataset not found locally. Downloading from Kaggle...")
    print(f"  Dataset : {DATASET_SLUG}")
    print(f"  Target  : {KAGGLE_DIR}\n")

    if not _ensure_kaggle_installed():
        return

    if not _check_kaggle_credentials():
        return

    os.makedirs(KAGGLE_DIR, exist_ok=True)

    result = subprocess.run(
        [
            sys.executable, "-m", "kaggle",
            "datasets", "download",
            "-d", DATASET_SLUG,
            "-p", KAGGLE_DIR,
            "--unzip",
        ],
        capture_output=False,   # show kaggle's own progress output live
        text=True,
    )

    if result.returncode != 0:
        print(f"\n  ✗ Download failed (exit code {result.returncode})")
        print("  Check your credentials and internet connection.")
        return

    csv_files = glob.glob(os.path.join(KAGGLE_DIR, "**/*.csv"), recursive=True)
    if csv_files:
        print(f"\n  ✓ Download complete - {len(csv_files)} CSV file(s) in {KAGGLE_DIR}")
    else:
        print(f"\n  ✗ Download appeared to succeed but no CSV files found in {KAGGLE_DIR}")


# ── Bank -> category hints ─────────────────────────────────────────────────────

BANK_HINTS: dict[str, str] = {
    "opay":         "Services",
    "palmpay":      "Services",
    "kuda":         "Services",
    "moniepoint":   "Services",
    "carbon":       "Services",
    "fairmoney":    "Services",
    "piggyvest":    "Services",
    "cowrywise":    "Services",
    "mtn momo":     "Airtime",
    "airtel money": "Airtime",
    "9mobile":      "Airtime",
}


# ── Keyword rules applied to the `related` column ─────────────────────────────

_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r'\b(mtn|airtel|glo|9mobile|smile|spectranet|ipnx|starlink|airtime|data|recharge|top.?up)\b', re.I), "Airtime"),
    (re.compile(r'\b(shoprite|spar|ebeano|grand square|hubmart|justrite|bestbuy mart|park.?n.?shop)\b', re.I), "Groceries"),
    (re.compile(r'\b(chicken republic|the place|bukka|mama cass|tastee|mr biggs|tantalizer|sweet sensation|kilimanjaro|kfc|cold stone|dominos?|pizza)\b', re.I), "Food"),
    (re.compile(r'\b(dstv|gotv|startimes|multichoice)\b', re.I), "Bills"),
    (re.compile(r'\b(ekedc|ikedc|aedc|phedc|eedc|phcn|nepa|electricity|prepaid meter|disco)\b', re.I), "Bills"),
    (re.compile(r'\b(lawma|water bill|internet bill|broadband)\b', re.I), "Bills"),
    (re.compile(r'\b(nnpc|oando|total|mobil|conoil|forte oil|petrol|fuel|filling station)\b', re.I), "Transport"),
    (re.compile(r'\b(uber|bolt|taxify|indriver|gigm|god is good|chisco|gig logistics|lagbus)\b', re.I), "Transport"),
    (re.compile(r'\b(healthplus|medplus|alpha pharma|swiss pharma|reddington|lagoon hospital|hygeia|hmo|nhis|pharmacy|hospital|clinic)\b', re.I), "Health"),
    (re.compile(r'\b(genesis cinema|silverbird|filmhouse|imax|steam|playstation|xbox|nintendo|concert)\b', re.I), "Entertainment"),
    (re.compile(r'\b(netflix|showmax|spotify|apple music|boomplay|audiomack|iroko|youtube premium|amazon prime|canva|microsoft 365)\b', re.I), "Subscription"),
    (re.compile(r'\b(donation|charity|tithe|offering|zakat|sadaqah|justgiving|red cross|food bank)\b', re.I), "Charity"),
    (re.compile(r'\b(rccg|winners chapel|mountain of fire|deeper life|living faith|mosque|cathedral|church)\b', re.I), "Charity"),
    (re.compile(r'\b(gift card|gift voucher|voucher|amazon gift|jumia gift)\b', re.I), "Gift"),
    (re.compile(r'\b(allowance|upkeep|pocket money|school fees|child support)\b', re.I), "Allowance"),
    (re.compile(r'\b(opay|palmpay|kuda|moniepoint|flutterwave|piggyvest|cowrywise|carbon|fairmoney|alat)\b', re.I), "Services"),
    (re.compile(r'\b(jumia|konga|jiji|payporte|slot)\b', re.I), "Services"),
]


def _infer_label(related: str, related_bank: str, holder_bank: str, amount: float) -> str:
    combined = f"{related} {related_bank} {holder_bank}".lower()

    # Level 1 - keyword match
    for pattern, category in _RULES:
        if pattern.search(combined):
            return category

    # Level 2 - bank name hint
    for bank, cat in BANK_HINTS.items():
        if bank in related_bank.lower() or bank in holder_bank.lower():
            return cat

    # Level 3 - amount-based probabilistic fallback
    return _amount_fallback(amount)


def _amount_fallback(amount: float) -> str:
    if amount <= 500:
        w = {"Airtime": 0.50, "Food": 0.25, "Transport": 0.15, "Others": 0.10}
    elif amount <= 2_000:
        w = {"Food": 0.30, "Airtime": 0.20, "Transport": 0.20, "Groceries": 0.10, "Health": 0.10, "Others": 0.10}
    elif amount <= 10_000:
        w = {"Groceries": 0.25, "Transport": 0.20, "Bills": 0.20, "Health": 0.10, "Services": 0.10, "Entertainment": 0.10, "Others": 0.05}
    elif amount <= 30_000:
        w = {"Bills": 0.30, "Services": 0.25, "Subscription": 0.15, "Health": 0.10, "Groceries": 0.10, "Others": 0.10}
    else:
        w = {"Bills": 0.35, "Services": 0.35, "Allowance": 0.15, "Others": 0.15}
    cats, probs = zip(*w.items())
    total = sum(probs)
    return random.choices(list(cats), weights=[p / total for p in probs], k=1)[0]


def _build_text(related: str, related_bank: str, holder_bank: str, amount: float) -> str:
    parts = []
    for val in [related, related_bank, holder_bank]:
        v = str(val).strip().lower()
        if v not in ("nan", "none", ""):
            parts.append(v)
    try:
        amt = float(amount)
        if   amt <= 500:    parts.append("small amount")
        elif amt <= 5_000:  parts.append("medium amount")
        elif amt <= 50_000: parts.append("large amount")
        else:               parts.append("very large amount")
    except (ValueError, TypeError):
        pass
    # Remove duplicates while preserving order
    seen, unique = set(), []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return " ".join(unique).strip()


def _load_file(path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path, encoding="utf-8",  on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    except Exception as e:
        print(f"    ✗ {os.path.basename(path)}: {e}")
        return None

    # Always print schema first
    print(f"\n  ┌─ {os.path.basename(path)}")
    print(f"  │  Rows    : {len(df):,}")
    print(f"  │  Columns : {list(df.columns)}")
    for col in df.columns:
        sample = df[col].dropna().iloc[0] if df[col].notna().any() else "N/A"
        print(f"  │  {col:<16} sample: {str(sample)[:60]}")
    print(f"  └{'─' * 52}")

    expected = {"amount", "related", "related_bank", "holder_bank"}
    missing  = expected - set(df.columns)
    if missing:
        print(f"  ⚠  Missing expected columns: {missing} - will use what's available.")

    rows = []
    for _, row in df.iterrows():
        try:
            amount       = float(row.get("amount",       0) or 0)
            related      = str(row.get("related",        ""))
            related_bank = str(row.get("related_bank",   ""))
            holder_bank  = str(row.get("holder_bank",    ""))
        except Exception:
            continue

        text = clean_text(_build_text(related, related_bank, holder_bank, amount))
        if not is_useful(text):
            continue

        label = _infer_label(related, related_bank, holder_bank, amount)
        rows.append({"text": text, "label": label})

    result = pd.DataFrame(rows)
    if result.empty:
        return None

    print(f"  ✓ {len(result):,} usable rows")
    counts = result["label"].value_counts()
    for lbl, n in counts.items():
        bar = "█" * int(n / counts.max() * 25)
        print(f"    {lbl:<16} {n:>6,}  {bar}")
    return result


# ── Public API ────────────────────────────────────────────────────────────────

def load() -> pd.DataFrame:
    # Auto-download if the directory doesn't exist or has no CSVs yet
    if not os.path.exists(KAGGLE_DIR) or not glob.glob(
        os.path.join(KAGGLE_DIR, "**/*.csv"), recursive=True
    ):
        _download_kaggle_dataset()

    csv_files = glob.glob(os.path.join(KAGGLE_DIR, "**/*.csv"), recursive=True)
    if not csv_files:
        print("  ✗ No CSV files found - skipping Kaggle source.")
        return pd.DataFrame(columns=["text", "label"])

    print(f"\n  Found {len(csv_files)} CSV file(s)")
    frames = [_load_file(f) for f in sorted(csv_files)]
    frames = [f for f in frames if f is not None]

    if not frames:
        return pd.DataFrame(columns=["text", "label"])

    combined = pd.concat(frames, ignore_index=True)
    print(f"\n  Total from Kaggle: {len(combined):,} rows")
    return combined


def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    df = load()
    df.to_csv(os.path.join(RAW_DIR, "source_kaggle.csv"), index=False)
    print(f"\n  Saved -> data/raw/source_kaggle.csv")


if __name__ == "__main__":
    run()
