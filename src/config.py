"""
src/config.py
─────────────
SmartSpend AI - single source of truth for all constants.
Every other file imports from here. Never hardcode values elsewhere.
"""

# ── Spending categories ────────────────────────────────────────────────────────
CATEGORIES = [
    "Others",
    "Groceries",
    "Entertainment",
    "Health",
    "Airtime",
    "Gift",
    "Services",
    "Transport",
    "Allowance",
    "Subscription",
    "Charity",
    "Food",
    "Bills",
]

NUM_LABELS = len(CATEGORIES)
LABEL2ID   = {label: idx for idx, label in enumerate(CATEGORIES)}
ID2LABEL   = {idx: label for label, idx in LABEL2ID.items()}

# ── Model settings ─────────────────────────────────────────────────────────────
DISTILBERT_BASE  = "distilbert-base-uncased"
MAX_LEN          = 64
BILSTM_MAX_LEN   = 32
BILSTM_MAX_VOCAB = 8_000

# ── Training hyperparameters ───────────────────────────────────────────────────
DISTILBERT_CFG = {
    "epochs":            15,
    "batch_size":        32,
    "lr":                2e-5,
    "weight_decay":      0.01,
    "warmup_frac":       0.1,
    "grad_clip":         1.0,
    "label_smoothing":   0.1,
}

BILSTM_CFG = {
    "epochs":            10,
    "batch_size":        64,
    "lr":                1e-3,
    "embed_dim":         128,
    "hidden_dim":        256,
    "num_layers":        2,
    "dropout":           0.3,
    "label_smoothing":   0.05,
}

# ── Data settings ──────────────────────────────────────────────────────────────
MAX_PER_CLASS       = 8_000
MIN_PER_CLASS       = 300
SYNTHETIC_PER_CLASS = 800

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

THIN_CLASSES = [
    "Charity", "Allowance", "Gift",
    "Subscription", "Entertainment", "Health", "Airtime",
    "Others", "Groceries", "Services", "Transport", "Bills",
]

# Per-class overrides for thin categories that need extra synthetic rows.
# Keys not listed here fall back to SYNTHETIC_PER_CLASS.
THIN_CLASS_COUNTS: dict[str, int] = {
    "Gift":      9_000,
    "Charity":   9_000,
    "Others":    9_000,
    "Groceries": 9_000,
    "Services":  9_000,
    "Transport": 9_000,
    "Bills":     9_000,
}

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_DIR        = "data/raw"
PROCESSED_DIR  = "data/processed"
CHECKPOINT_DIR = "checkpoints"
BEST_CKPT_DIR  = "checkpoints/best"
MODEL_EXPORT   = "model-export"
KAGGLE_DIR     = "data/raw/kaggle"

HUGGINGFACE_DATASET = "electricsheepafrica/nigerian-banking-retail-transactions"

# ── Inference ──────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75

# Fixed heuristic score assigned when a keyword rule matches; not a probability.
RULE_CONFIDENCE = 0.9

# Maximum number of debit texts sent to the model in one forward pass.
INFERENCE_BATCH_SIZE = 64
