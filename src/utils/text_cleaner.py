"""
src/utils/text_cleaner.py
─────────────────────────
SmartSpend AI - Nigerian bank statement noise removal.
Shared by every data source loader and the training pipeline.
"""

import re

_NOISE = re.compile(
    r'\bpos\s*(purchase|term|txn|terminal)?\s*\d*\b'
    r'|\batm\s*(withdrawal|wdl|cash)?\b'
    r'|\bnip\s*(credit|debit|transfer)?\s*(from|to)?\b'
    r'|\bneft\b'
    r'|\brtgs\b'
    r'|\bussd\b'
    r'|\bmob(ile)?\s*(trf|transfer|banking)?\b'
    r'|\bweb\s*(pay|payment|banking)?\b'
    r'|\bft\d{8,}\b'
    r'|\bses\d+\b'
    r'|\b\d{10,}\b'
    r'|\b0[7-9]\d{9}\b'
    r'|\*{2,}[\w\d]*'
    r'|\b(lagos|abuja|ph|port harcourt|kano|ibadan|enugu|owerri|warri|benin city|jos|kaduna|abeokuta|aba|uyo|calabar)\b'
    r'|\b(ltd|plc|nig\.?|nigeria|limited|co\.?|llc)\b'
    r'|\b(lga|state|fct)\b'
    r'|[^\w\s\-&\']'
    r'|\s{2,}',
    re.IGNORECASE,
)


def clean_text(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.lower().strip()
    text = _NOISE.sub(' ', text)
    text = ' '.join(text.split())
    return text


def is_useful(text: str, min_len: int = 4) -> bool:
    if len(text) < min_len:
        return False
    if re.match(r'^[\d\s]+$', text):
        return False
    return True
