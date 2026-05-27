"""
src/training/export_tfjs.py
────────────────────────────
SmartSpend AI - exports the fine-tuned model to TF.js for browser inference.

Run:
  python -m src.training.export_tfjs --model distilbert --quantise
  python -m src.training.export_tfjs --model bilstm

Output -> model-export/
  tfjs/model.json + *.bin   TF.js graph model
  vocab.json                tokeniser vocabulary
  config.json               categories, noise patterns, keyword rules
"""

import os
import json
import argparse
import tempfile
import subprocess
import torch
import numpy as np

from src.config import (
    CATEGORIES, LABEL2ID, ID2LABEL,
    BEST_CKPT_DIR, MODEL_EXPORT,
    BILSTM_CFG, BILSTM_MAX_LEN, CONFIDENCE_THRESHOLD,
)

NOISE_PATTERNS = [
    r"\bpos\s*(purchase|term|txn|terminal)?\s*\d*\b",
    r"\batm\s*(withdrawal|wdl|cash)?\b",
    r"\bnip\s*(credit|debit|transfer)?\s*(from|to)?\b",
    r"\bneft\b", r"\bussd\b",
    r"\bmob(ile)?\s*(trf|transfer|banking)?\b",
    r"\bweb\s*(pay|payment|banking)?\b",
    r"\bft\d{8,}\b", r"\b\d{10,}\b", r"\b0[7-9]\d{9}\b",
    r"\*{2,}[\w\d]*",
    r"\b(lagos|abuja|ph|kano|ibadan|enugu|owerri|warri|kaduna)\b",
    r"\b(ltd|plc|nig\.?|nigeria|limited|co\.?)\b",
    r"[^\w\s\-&']", r"\s{2,}",
]

KEYWORD_RULES = [
    {"pattern": r"\b(mtn|airtel|glo|9mobile|smile|spectranet|ipnx|airtime|data bundle|recharge)\b", "category": "Airtime"},
    {"pattern": r"\b(shoprite|spar|ebeano|grand square|hubmart|justrite)\b",                        "category": "Groceries"},
    {"pattern": r"\b(chicken republic|the place|bukka|mama cass|tastee|mr biggs|kfc|cold stone|dominos?)\b", "category": "Food"},
    {"pattern": r"\b(dstv|gotv|startimes|multichoice)\b",                                            "category": "Bills"},
    {"pattern": r"\b(ekedc|ikedc|aedc|phedc|eedc|phcn|nepa|electricity|prepaid meter)\b",           "category": "Bills"},
    {"pattern": r"\b(nnpc|oando|total|mobil|conoil|forte oil|petrol|fuel station)\b",                "category": "Transport"},
    {"pattern": r"\b(uber|bolt|taxify|indriver|gigm|god is good|chisco)\b",                         "category": "Transport"},
    {"pattern": r"\b(healthplus|medplus|alpha pharma|reddington|lagoon hospital|hygeia|nhis)\b",     "category": "Health"},
    {"pattern": r"\b(genesis cinema|silverbird|filmhouse|imax|steam|playstation|xbox)\b",            "category": "Entertainment"},
    {"pattern": r"\b(netflix|showmax|spotify|apple music|boomplay|iroko|youtube premium|amazon prime)\b", "category": "Subscription"},
    {"pattern": r"\b(opay|palmpay|kuda|moniepoint|flutterwave|piggyvest|cowrywise|carbon|fairmoney)\b", "category": "Services"},
    {"pattern": r"\b(jumia|konga|jiji|payporte)\b",                                                  "category": "Services"},
    {"pattern": r"\b(donation|charity|tithe|offering|zakat|sadaqah|church|mosque)\b",                "category": "Charity"},
    {"pattern": r"\b(gift card|gift voucher|voucher|jumia gift)\b",                                  "category": "Gift"},
    {"pattern": r"\b(allowance|upkeep|pocket money|school fees|child support)\b",                    "category": "Allowance"},
]


def _tfjs_convert(saved_model_dir, tfjs_dir, quantise):
    cmd = [
        "tensorflowjs_converter",
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        "--signature_name=serving_default",
        "--saved_model_tags=serve",
    ]
    if quantise:
        cmd.append("--quantize_uint8=*")
    cmd += [saved_model_dir, tfjs_dir]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"tensorflowjs_converter failed:\n{r.stderr}")
    total = sum(os.path.getsize(os.path.join(tfjs_dir, f)) for f in os.listdir(tfjs_dir))
    print(f"  ✓ TF.js model ({total/1e6:.1f} MB) -> {tfjs_dir}")


def _write_config(out_dir, model_type, quantised, extra):
    cfg = {
        "model_name":           "SmartSpend AI",
        "categories":           CATEGORIES,
        "id2label":             {str(i): l for i, l in enumerate(CATEGORIES)},
        "label2id":             LABEL2ID,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_type":           model_type,
        "quantised":            quantised,
        "tfjs_model_url":       "tfjs/model.json",
        "vocab_url":            "vocab.json",
        "noise_patterns":       NOISE_PATTERNS,
        "keyword_rules":        KEYWORD_RULES,
        **extra,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print("  ✓ config.json")


def export_distilbert(checkpoint, out_dir, quantise):
    import tensorflow as tf
    from transformers import (
        DistilBertForSequenceClassification, DistilBertTokenizerFast,
        TFDistilBertForSequenceClassification,
    )

    print(f"\n[1/4] Loading fine-tuned DistilBERT from: {checkpoint}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint)
    pt_model  = DistilBertForSequenceClassification.from_pretrained(checkpoint)
    pt_model.eval()
    print(f"      ✓ {sum(p.numel() for p in pt_model.parameters()):,} parameters")

    print("[2/4] Loading TF DistilBERT architecture...")
    tf_model = TFDistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(CATEGORIES))

    print("[2/4] Copying fine-tuned classifier head PyTorch -> TF...")
    with torch.no_grad():
        W_pre = pt_model.classifier.pre_classifier.weight.numpy()
        b_pre = pt_model.classifier.pre_classifier.bias.numpy()
        W_cls = pt_model.classifier.classifier.weight.numpy()
        b_cls = pt_model.classifier.classifier.bias.numpy()
    tf_model.classifier.pre_classifier.set_weights([W_pre.T, b_pre])
    tf_model.classifier.classifier.set_weights([W_cls.T, b_cls])
    print("      ✓ Weights transferred")

    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 64], dtype=tf.int32, name="input_ids"),
        tf.TensorSpec(shape=[None, 64], dtype=tf.int32, name="attention_mask"),
    ])
    def serve(input_ids, attention_mask):
        out = tf_model(input_ids=input_ids, attention_mask=attention_mask, training=False)
        return {"probabilities": tf.nn.softmax(out.logits, axis=-1)}

    tfjs_dir = os.path.join(out_dir, "tfjs")
    with tempfile.TemporaryDirectory() as tmp:
        sm_dir = os.path.join(tmp, "savedmodel")
        print("[3/4] Saving TF SavedModel...")
        tf.saved_model.save(tf_model, sm_dir, signatures={"serving_default": serve})
        print(f"[3/4] Converting to TF.js {'(quantised)' if quantise else ''}...")
        _tfjs_convert(sm_dir, tfjs_dir, quantise)

    print("[4/4] Exporting vocab and config...")
    vocab = tokenizer.get_vocab()
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"      ✓ vocab.json ({len(vocab):,} tokens)")

    _write_config(out_dir, "distilbert", quantise, {
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token_id": tokenizer.sep_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "max_len": 64,
    })


def export_bilstm(checkpoint, out_dir, quantise):
    import tensorflow as tf
    from src.models.bilstm_model import BiLSTMClassifier, load_vocab

    vocab_path = os.path.join(checkpoint, "vocab.json")
    model_path = os.path.join(checkpoint, "bilstm.pt")

    print(f"\n[1/4] Loading fine-tuned BiLSTM from: {checkpoint}")
    vocab    = load_vocab(vocab_path)
    cfg      = BILSTM_CFG
    pt_model = BiLSTMClassifier(vocab_size=len(vocab)).to("cpu")
    pt_model.load_state_dict(torch.load(model_path, map_location="cpu"))
    pt_model.eval()
    print(f"      ✓ Vocab: {len(vocab):,} tokens")

    print("[2/4] Rebuilding BiLSTM in Keras...")
    inputs  = tf.keras.Input(shape=(BILSTM_MAX_LEN,), dtype=tf.int32, name="input_ids")
    masks   = tf.keras.Input(shape=(BILSTM_MAX_LEN,), dtype=tf.int32, name="attention_mask")
    x = tf.keras.layers.Embedding(len(vocab), cfg["embed_dim"], mask_zero=True)(inputs)
    for i in range(cfg["num_layers"]):
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(cfg["hidden_dim"], return_sequences=True), name=f"bilstm_{i}")(x)
    mf = tf.cast(tf.expand_dims(masks, -1), tf.float32)
    x  = tf.reduce_sum(x * mf, 1) / tf.reduce_sum(mf, 1)
    x  = tf.keras.layers.Dense(128, activation="relu", name="fc1")(x)
    x  = tf.keras.layers.Dense(len(CATEGORIES), activation="softmax", name="output")(x)
    tf_model = tf.keras.Model(inputs=[inputs, masks], outputs=x)

    print("[2/4] Copying weights PyTorch -> Keras...")
    with torch.no_grad():
        tf_model.get_layer("embedding").set_weights(
            [pt_model.embedding.weight.numpy()])
        for i in range(cfg["num_layers"]):
            lstm = pt_model.lstm
            bidi = tf_model.get_layer(f"bilstm_{i}")
            Wif = lstm.weight_ih_l0.numpy(); Whf = lstm.weight_hh_l0.numpy()
            bf  = lstm.bias_ih_l0.numpy() + lstm.bias_hh_l0.numpy()
            Wib = lstm.weight_ih_l0_reverse.numpy(); Whb = lstm.weight_hh_l0_reverse.numpy()
            bb  = lstm.bias_ih_l0_reverse.numpy() + lstm.bias_hh_l0_reverse.numpy()
            bidi.forward_layer.set_weights([Wif.T, Whf.T, bf])
            bidi.backward_layer.set_weights([Wib.T, Whb.T, bb])
        W1,b1 = pt_model.classifier[0].weight.numpy(), pt_model.classifier[0].bias.numpy()
        W2,b2 = pt_model.classifier[3].weight.numpy(), pt_model.classifier[3].bias.numpy()
        tf_model.get_layer("fc1").set_weights([W1.T, b1])
        tf_model.get_layer("output").set_weights([W2.T, b2])
    print("      ✓ Weights transferred")

    tfjs_dir = os.path.join(out_dir, "tfjs")
    with tempfile.TemporaryDirectory() as tmp:
        sm_dir = os.path.join(tmp, "savedmodel")
        print("[3/4] Saving TF SavedModel...")
        tf_model.export(sm_dir)
        print(f"[3/4] Converting to TF.js {'(quantised)' if quantise else ''}...")
        _tfjs_convert(sm_dir, tfjs_dir, quantise)

    print("[4/4] Exporting vocab and config...")
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    print(f"      ✓ vocab.json ({len(vocab):,} tokens)")

    _write_config(out_dir, "bilstm", quantise, {
        "pad_token_id": vocab.get("<PAD>", 0),
        "unk_token_id": vocab.get("<UNK>", 1),
        "cls_token_id": None,
        "sep_token_id": None,
        "max_len": BILSTM_MAX_LEN,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    choices=["distilbert","bilstm"], default="distilbert")
    parser.add_argument("--checkpoint", default=BEST_CKPT_DIR)
    parser.add_argument("--out",      default=MODEL_EXPORT)
    parser.add_argument("--quantise", action="store_true",
                        help="uint8 quantisation: ~4x smaller, ~1% accuracy drop")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("=" * 55)
    print("  SmartSpend AI -- Exporting model to TF.js")
    print("=" * 55)
    print(f"  Model      : {args.model}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Output     : {args.out}")
    print(f"  Quantise   : {args.quantise}")

    if args.model == "distilbert":
        export_distilbert(args.checkpoint, args.out, args.quantise)
    else:
        export_bilstm(args.checkpoint, args.out, args.quantise)

    total = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(args.out) for f in files
    )
    print(f"""
{'=' * 55}
  Done -- {args.out}/ ({total/1e6:.0f} MB total)

  model-export/
  ├── tfjs/model.json    your fine-tuned model graph
  ├── tfjs/*.bin         your fine-tuned weights
  ├── vocab.json         tokeniser vocabulary
  └── config.json        categories, rules, threshold

  Host model-export/ on a CDN and use smartspend-browser
  to run it directly in the browser.
{'=' * 55}
""")


if __name__ == "__main__":
    main()
