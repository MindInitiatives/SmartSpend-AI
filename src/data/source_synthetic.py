"""
src/data/source_synthetic.py
────────────────────────────
SmartSpend AI - generates synthetic training data for thin categories
using Faker and Nigerian merchant/narration templates.

Output: data/raw/source_synthetic.csv
"""

import os
import random
import pandas as pd
from faker import Faker

from src.config import RAW_DIR, THIN_CLASSES, SYNTHETIC_PER_CLASS

fake = Faker("en_GB")
fake.seed_instance(42)
random.seed(42)


def _amt():
    return str(random.choice([200, 300, 500, 1000, 1500, 2000, 3000, 5000, 10000, 20000]))

def _phone():
    return f"{random.choice(['0803','0805','0806','0810','0813','0901','0903'])}{random.randint(1000000,9999999)}"


TEMPLATES: dict[str, list] = {
    "Charity": [
        lambda: f"donation to {random.choice(['red cross nigeria','lagos food bank','give1project','africaid'])}",
        lambda: f"tithe payment {random.choice(['rccg','winners chapel','mountain of fire','deeper life'])}",
        lambda: f"church offering {fake.word()} branch",
        lambda: f"zakat transfer {_amt()} ramadan",
        lambda: f"sadaqah {random.choice(['mosque','islamic centre'])}",
        lambda: f"justgiving {fake.last_name()} fundraiser",
        lambda: f"donation oxfam nigeria {_amt()}",
        lambda: f"cancer research donation nigeria",
    ],
    "Allowance": [
        lambda: f"upkeep transfer {fake.first_name().lower()} {_phone()}",
        lambda: f"transfer {fake.first_name().lower()} monthly allowance",
        lambda: f"school fees {fake.last_name()} child",
        lambda: f"weekly upkeep {fake.first_name().lower()}",
        lambda: f"pocket money {fake.first_name().lower()}",
        lambda: f"children upkeep {random.choice(['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])}",
        lambda: f"family allowance {fake.first_name().lower()}",
    ],
    "Gift": [
        lambda: f"jumia gift card {_amt()}",
        lambda: f"konga voucher online {_amt()}",
        lambda: f"amazon gift card purchase",
        lambda: f"gift voucher {random.choice(['shoprite','spar','slot'])}",
        lambda: f"gift transfer {fake.first_name().lower()} birthday",
        lambda: f"christmas gift {random.choice(['shoprite','slot','adidas'])}",
        lambda: f"eid gift card {random.choice(['jumia','konga'])} {_amt()}",
    ],
    "Subscription": [
        lambda: f"netflix {random.choice(['monthly','standard','premium'])} plan",
        lambda: f"showmax {random.choice(['monthly','annual'])} plan",
        lambda: f"spotify premium {_amt()}",
        lambda: f"apple music subscription {_amt()}",
        lambda: f"boomplay music {random.choice(['monthly','annual'])}",
        lambda: f"audiomack premium {_amt()}",
        lambda: f"iroko tv {random.choice(['monthly','annual'])} plan",
        lambda: f"youtube premium monthly",
        lambda: f"amazon prime video {_amt()}",
        lambda: f"canva pro subscription {_amt()}",
        lambda: f"microsoft 365 {random.choice(['personal','family'])} plan",
        lambda: f"chatgpt plus monthly subscription",
    ],
    "Entertainment": [
        lambda: f"genesis cinemas {random.choice(['lekki','maryland','palms'])}",
        lambda: f"silverbird cinemas {random.choice(['vi','galleria','abuja'])} {_amt()}",
        lambda: f"filmhouse imax {random.choice(['maryland','lekki'])}",
        lambda: f"terra kulture victoria island",
        lambda: f"steam game purchase {_amt()}",
        lambda: f"playstation store {random.choice(['ps4','ps5'])} game",
        lambda: f"xbox game pass {random.choice(['monthly','annual'])}",
        lambda: f"event ticket {fake.city()} {_amt()}",
        lambda: f"concert ticket {fake.last_name()} show",
    ],
    "Health": [
        lambda: f"healthplus pharmacy {random.choice(['lekki','vi','ikeja','abuja'])}",
        lambda: f"medplus {random.choice(['maryland','festac','surulere'])}",
        lambda: f"alpha pharma {fake.city().lower()} {_amt()}",
        lambda: f"hygeia hmo {random.choice(['monthly','annual'])} premium",
        lambda: f"reliance hmo premium {_amt()}",
        lambda: f"reddington hospital {random.choice(['consultation','lab test'])}",
        lambda: f"lagoon hospital {random.choice(['vi','apapa','ikeja'])}",
        lambda: f"drugstoc pharmacy {_amt()}",
        lambda: f"nhis contribution {_amt()}",
    ],
    "Airtime": [
        lambda: f"mtn airtime {random.choice(['200','500','1000','1500'])}",
        lambda: f"airtel data bundle {random.choice(['1gb','2gb','5gb','10gb'])}",
        lambda: f"glo data {random.choice(['weekly','monthly'])} {_amt()}",
        lambda: f"9mobile recharge {random.choice(['200','500','1000'])}",
        lambda: f"mtn recharge card {_amt()}",
        lambda: f"smile internet monthly {_amt()}",
        lambda: f"spectranet monthly data {_amt()}",
        lambda: f"ipnx internet {random.choice(['monthly','annual'])} {_amt()}",
    ],
}


def load() -> pd.DataFrame:
    print(f"  Generating {SYNTHETIC_PER_CLASS} synthetic examples per thin class:")
    rows = []
    for label in THIN_CLASSES:
        templates = TEMPLATES.get(label, [])
        if not templates:
            print(f"    {label}: no templates defined - skipping")
            continue
        batch = [{"text": random.choice(templates)(), "label": label}
                 for _ in range(SYNTHETIC_PER_CLASS)]
        rows.extend(batch)
        print(f"    {label:<16} {len(batch):,} rows")

    df = pd.DataFrame(rows)
    df["text"] = df["text"].str.lower().str.strip()
    print(f"\n  Total synthetic: {len(df):,} rows")
    return df


def run():
    os.makedirs(RAW_DIR, exist_ok=True)
    df = load()
    df.to_csv(os.path.join(RAW_DIR, "source_synthetic.csv"), index=False)
    print(f"\n  Saved → data/raw/source_synthetic.csv")


if __name__ == "__main__":
    run()
