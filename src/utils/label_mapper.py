"""
src/utils/label_mapper.py
─────────────────────────
SmartSpend AI - maps transaction signals to spending categories.
Used by every data source loader.
"""

MCC_MAP: dict[str, str] = {
    "5411": "Groceries", "5311": "Groceries", "5331": "Groceries",
    "5812": "Food",      "5814": "Food",      "5811": "Food",
    "4814": "Airtime",   "4812": "Airtime",   "4816": "Airtime",
    "4899": "Bills",     "4900": "Bills",     "4911": "Bills",
    "4941": "Bills",     "4952": "Bills",
    "5541": "Transport", "5542": "Transport", "7523": "Transport",
    "4111": "Transport", "4121": "Transport", "7513": "Transport",
    "5912": "Health",    "8011": "Health",    "8021": "Health",
    "8062": "Health",    "8099": "Health",
    "7832": "Entertainment", "7941": "Entertainment", "7999": "Entertainment",
    "5968": "Subscription", "7372": "Subscription",
    "5651": "Services",  "5732": "Services",  "5999": "Services",
    "6012": "Services",  "6099": "Services",  "7389": "Services",
    "5947": "Gift",
    "8398": "Charity",   "8661": "Charity",
}

MERCHANT_KEYWORD_RULES: list[tuple[list[str], str]] = [
    (["mtn", "airtel", "glo", "9mobile", "smile", "spectranet", "ipnx", "starlink"], "Airtime"),
    (["shoprite", "spar", "ebeano", "grand square", "hubmart", "justrite", "bestbuy mart"], "Groceries"),
    (["bukka", "chicken republic", "the place", "tastee", "mr biggs", "mama cass",
      "sweet sensation", "tantalizer", "kilimanjaro", "dominos", "kfc", "cold stone"], "Food"),
    (["dstv", "gotv", "startimes", "multichoice"], "Bills"),
    (["ekedc", "ikedc", "aedc", "phedc", "eedc", "phcn", "nepa", "electricity", "prepaid meter"], "Bills"),
    (["nnpc", "oando", "total", "mobil", "conoil", "forte oil"], "Transport"),
    (["uber", "bolt", "taxify", "indriver", "gigm", "god is good", "chisco", "abc transport"], "Transport"),
    (["healthplus", "medplus", "alpha pharma", "swiss pharma", "reddington",
      "lagoon hospital", "hygeia", "nhis"], "Health"),
    (["netflix", "showmax", "spotify", "apple music", "boomplay", "audiomack",
      "iroko", "youtube premium", "amazon prime", "canva"], "Subscription"),
    (["genesis cinema", "silverbird", "filmhouse", "imax"], "Entertainment"),
    (["steam", "playstation", "xbox", "nintendo"], "Entertainment"),
    (["opay", "palmpay", "kuda", "moniepoint", "flutterwave", "piggyvest",
      "cowrywise", "carbon", "fairmoney", "alat"], "Services"),
    (["jumia", "konga", "jiji", "payporte"], "Services"),
    (["donation", "charity", "tithe", "offering", "zakat", "sadaqah",
      "justgiving", "red cross", "food bank"], "Charity"),
    (["rccg", "winners chapel", "mountain of fire", "deeper life",
      "living faith", "mosque", "cathedral"], "Charity"),
    (["gift card", "gift voucher", "voucher", "amazon gift", "jumia gift"], "Gift"),
    (["allowance", "upkeep", "pocket money", "school fees", "child support"], "Allowance"),
]

BANK_CATEGORY_HINTS: dict[str, str] = {
    "opay": "Services", "palmpay": "Services", "kuda": "Services",
    "moniepoint": "Services", "carbon": "Services", "fairmoney": "Services",
    "piggyvest": "Services", "cowrywise": "Services",
    "mtn momo": "Airtime", "airtel money": "Airtime",
}


def mcc_to_category(mcc: str) -> str | None:
    return MCC_MAP.get(str(mcc).strip().zfill(4))


def merchant_to_category(merchant: str) -> str | None:
    lower = merchant.lower().strip()
    for keywords, category in MERCHANT_KEYWORD_RULES:
        if any(kw in lower for kw in keywords):
            return category
    return None


def map_row(mcc: str, merchant: str, channel: str) -> str:
    if mcc and mcc not in ("nan", ""):
        cat = mcc_to_category(mcc)
        if cat:
            return cat
    if merchant and merchant not in ("nan", ""):
        cat = merchant_to_category(merchant)
        if cat:
            return cat
    if str(channel).lower() == "ussd":
        return "Airtime"
    return "Others"
