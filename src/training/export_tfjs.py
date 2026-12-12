"""
src/training/export_tfjs.py
────────────────────────────
SmartSpend AI — exports the fine-tuned model to TF.js for browser inference.

Run:
  python -m src.training.export_tfjs --model distilbert --quantise
  python -m src.training.export_tfjs --model bilstm

Output -> model-export/
  tfjs/model.json + *.bin   TF.js graph model
  vocab.json                tokeniser vocabulary
  config.json               categories, noise patterns, keyword rules
"""

import os
import sys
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


def _patch_tfjs_imports():
    """
    Stub out all broken optional imports in tensorflowjs before loading it.

    tensorflowjs unconditionally imports several optional packages at the
    module level. Any one of them being missing or version-incompatible
    crashes the entire import. We stub them all with empty modules so
    tensorflowjs loads successfully. None of these packages are used
    during SavedModel -> TF.js conversion for a standard Keras/TF model.

    Packages stubbed:
      tensorflow_decision_forests  -- TFDF support (unconditional import)
      jax / jax.experimental.*    -- JAX model conversion support
      flax                        -- Flax (JAX neural net library) support
    """
    import types

    # Every module we want to stub, plus any sub-modules tensorflowjs accesses
    STUBS = [
        # TFDF
        "tensorflow_decision_forests",
        "tensorflow_decision_forests.keras",
        "tensorflow_decision_forests.keras.core",
        "tensorflow_decision_forests.component",
        "tensorflow_decision_forests.component.inspector",
        "tensorflow_decision_forests.component.inspector.inspector",
        "tensorflow_decision_forests.component.py_tree",
        "tensorflow_decision_forests.component.py_tree.condition",
        "tensorflow_decision_forests.component.py_tree.dataspec",

        # JAX
        "jax",
        "jax.numpy",
        "jax.experimental",
        "jax.experimental.jax2tf",
        "jax.experimental.jax2tf.shape_poly",
        "jaxlib",
        "jaxlib.xla_extension",

        # Flax
        "flax",
        "flax.linen",
    ]

    def _make_stub(mod_name):
        """
        Create a stub module where any attribute access returns:
          - a dummy class (for uppercase names, e.g. PolyShape, ndarray)
          - a child stub module (for lowercase names, e.g. shape_poly.something)

        Uses PEP 562 module-level __getattr__ (stored in __dict__), which is
        the only __getattr__ mechanism that ModuleType.__getattribute__ honours.
        Setting stub.__class__ to a type with a class-level __getattr__ does NOT
        work for modules — only __dict__["__getattr__"] is checked.
        """
        stub = types.ModuleType(mod_name)

        def __getattr__(k):
            # Dunder attributes not in __dict__ (e.g. __spec__, __file__, __loader__)
            # must raise AttributeError — returning a child stub causes infinite
            # recursion when Python's _module_repr accesses __spec__ to build a repr.
            if k.startswith("__") and k.endswith("__"):
                raise AttributeError(k)
            if k and k[0].isupper():
                # Return a dummy class so it can be used as a type, annotation,
                # or assigned (e.g. PolyShape = shape_poly.PolyShape).
                dummy = type(k, (), {
                    "__init__":          lambda self, *a, **kw: None,
                    "__class_getitem__": classmethod(lambda cls, *a: cls),
                })
                stub.__dict__[k] = dummy   # cache so __getattr__ isn't called twice
                return dummy
            # Lowercase -> return a child stub, also with PEP-562 __getattr__
            child = _make_stub(f"{mod_name}.{k}")
            stub.__dict__[k] = child
            return child

        stub.__dict__["__getattr__"] = __getattr__
        return stub

    for name in STUBS:
        # Always force-override: jax 0.10+ fails during import on numpy < 2.x,
        # leaving a broken entry (or no entry) in sys.modules. Unconditionally
        # replacing it with a smart stub ensures tensorflow and tensorflowjs
        # can both import without error.
        sys.modules[name] = _make_stub(name)


def _tfjs_convert_savedmodel(saved_model_dir, tfjs_dir, quantise):
    """
    Convert a TF SavedModel to TF.js using the tensorflowjs Python API directly.

    We call the Python API instead of the CLI because every version of
    tensorflowjs unconditionally does `import tensorflow_decision_forests`
    on startup, which crashes whether the package is installed or not
    (either a protobuf version conflict or ModuleNotFoundError).

    The fix: stub out tensorflow_decision_forests with an empty module before
    importing tensorflowjs, so the import succeeds and the conversion proceeds.
    We never use TFDF functionality, so the stub has no effect on output.
    """
    _patch_tfjs_imports()

    try:
        from tensorflowjs.converters import tf_saved_model_conversion_v2
    except ImportError as e:
        raise RuntimeError(
            f"Could not import tensorflowjs: {e}\n"
            "Install with: pip install tensorflowjs"
        ) from e

    os.makedirs(tfjs_dir, exist_ok=True)

    quantization_dtype_map = {"uint8": []} if quantise else None

    print(f"      Converting via Python API...")
    tf_saved_model_conversion_v2.convert_tf_saved_model(
        saved_model_dir,
        tfjs_dir,
        signature_def="serving_default",
        saved_model_tags="serve",
        quantization_dtype_map=quantization_dtype_map,
    )

    total = sum(
        os.path.getsize(os.path.join(tfjs_dir, f))
        for f in os.listdir(tfjs_dir)
    )
    print(f"  ✓ TF.js model ({total/1e6:.1f} MB) -> {tfjs_dir}")


def _tfjs_convert_keras(keras_path, tfjs_dir, quantise):
    """Convert a .keras file to TF.js using the Python API."""
    _patch_tfjs_imports()

    try:
        from tensorflowjs.converters import keras_tfjs_loader
    except ImportError as e:
        raise RuntimeError(f"Could not import tensorflowjs: {e}") from e

    os.makedirs(tfjs_dir, exist_ok=True)
    quantization_dtype_map = {"uint8": []} if quantise else None

    keras_tfjs_loader.save_keras_model(
        keras_path, tfjs_dir,
        quantization_dtype_map=quantization_dtype_map,
    )

    total = sum(
        os.path.getsize(os.path.join(tfjs_dir, f))
        for f in os.listdir(tfjs_dir)
    )
    print(f"  ✓ TF.js model ({total/1e6:.1f} MB) -> {tfjs_dir}")


def _tfjs_convert(model_path_or_dir, tfjs_dir, quantise, is_keras_file=False):
    """Dispatcher — routes to the correct converter based on input format."""
    if is_keras_file:
        _tfjs_convert_keras(model_path_or_dir, tfjs_dir, quantise)
    else:
        _tfjs_convert_savedmodel(model_path_or_dir, tfjs_dir, quantise)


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
    """
    Export fine-tuned DistilBERT to TF.js.

    transformers 5.x removed TFDistilBertForSequenceClassification, so we build
    a minimal TF Keras DistilBERT from scratch and copy ALL fine-tuned weights
    (encoder + classifier head) from the PyTorch checkpoint.
    """
    _patch_tfjs_imports()   # must run before TF import to stub jax on numpy<2
    import tensorflow as tf
    import numpy as np
    from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

    # ── distilbert-base-uncased config ────────────────────────────────────────
    VOCAB_SIZE = 30522
    MAX_POS    = 512
    HIDDEN     = 768
    N_LAYERS   = 6
    N_HEADS    = 12
    FFN_DIM    = 3072
    MAX_LEN    = 64
    N_CLASSES  = len(CATEGORIES)

    print(f"\n[1/4] Loading fine-tuned DistilBERT from: {checkpoint}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint)
    pt_model  = DistilBertForSequenceClassification.from_pretrained(checkpoint)
    pt_model.eval()
    print(f"      ✓ {sum(p.numel() for p in pt_model.parameters()):,} parameters")

    # ── Pure tf.Module DistilBERT (no Keras) ──────────────────────────────────
    # tf.keras.Model + tf.saved_model.save fails in TF 2.19/Keras 3 because
    # Keras auto-generates a serving_default(inputs) that only accepts ONE
    # positional arg.  TF traces that function during save and raises TypeError
    # (missing attention_mask).  A pure tf.Module with tf.Variable attributes
    # has NO Keras overhead and serialises cleanly — the same pattern used by
    # PureTFBiLSTM.
    print("[2/4] Building pure tf.Module DistilBERT and loading weights...")

    sd = {k: v.detach().numpy().astype(np.float32) for k, v in pt_model.state_dict().items()}

    class DistilBertModule(tf.Module):
        def __init__(self):
            super().__init__(name="smartspend_distilbert")

            def V(arr, name): return tf.Variable(arr, trainable=False, name=name)

            # Embeddings
            self.word_emb = V(sd["distilbert.embeddings.word_embeddings.weight"],  "word_emb")
            self.pos_emb  = V(sd["distilbert.embeddings.position_embeddings.weight"], "pos_emb")
            self.emb_g    = V(sd["distilbert.embeddings.LayerNorm.weight"],         "emb_g")
            self.emb_b    = V(sd["distilbert.embeddings.LayerNorm.bias"],           "emb_b")

            # 6 transformer layers stored as a list-of-dicts (tracked by tf.Module)
            self.lyr = []
            for i in range(N_LAYERS):
                p = f"distilbert.transformer.layer.{i}"
                self.lyr.append({
                    "q_w": V(sd[f"{p}.attention.q_lin.weight"].T,   f"l{i}_q_w"),
                    "q_b": V(sd[f"{p}.attention.q_lin.bias"],        f"l{i}_q_b"),
                    "k_w": V(sd[f"{p}.attention.k_lin.weight"].T,   f"l{i}_k_w"),
                    "k_b": V(sd[f"{p}.attention.k_lin.bias"],        f"l{i}_k_b"),
                    "v_w": V(sd[f"{p}.attention.v_lin.weight"].T,   f"l{i}_v_w"),
                    "v_b": V(sd[f"{p}.attention.v_lin.bias"],        f"l{i}_v_b"),
                    "o_w": V(sd[f"{p}.attention.out_lin.weight"].T, f"l{i}_o_w"),
                    "o_b": V(sd[f"{p}.attention.out_lin.bias"],      f"l{i}_o_b"),
                    "sa_g": V(sd[f"{p}.sa_layer_norm.weight"],       f"l{i}_sa_g"),
                    "sa_b": V(sd[f"{p}.sa_layer_norm.bias"],         f"l{i}_sa_b"),
                    "f1_w": V(sd[f"{p}.ffn.lin1.weight"].T,         f"l{i}_f1_w"),
                    "f1_b": V(sd[f"{p}.ffn.lin1.bias"],              f"l{i}_f1_b"),
                    "f2_w": V(sd[f"{p}.ffn.lin2.weight"].T,         f"l{i}_f2_w"),
                    "f2_b": V(sd[f"{p}.ffn.lin2.bias"],              f"l{i}_f2_b"),
                    "on_g": V(sd[f"{p}.output_layer_norm.weight"],   f"l{i}_on_g"),
                    "on_b": V(sd[f"{p}.output_layer_norm.bias"],     f"l{i}_on_b"),
                })

            # Classifier head
            self.pre_w = V(sd["pre_classifier.weight"].T, "pre_w")
            self.pre_b = V(sd["pre_classifier.bias"],     "pre_b")
            self.cls_w = V(sd["classifier.weight"].T,     "cls_w")
            self.cls_b = V(sd["classifier.bias"],         "cls_b")

        @staticmethod
        def _ln(x, g, b, eps=1e-12):
            mean = tf.reduce_mean(x, axis=-1, keepdims=True)
            var  = tf.reduce_mean(tf.square(x - mean), axis=-1, keepdims=True)
            return (x - mean) / tf.sqrt(var + eps) * g + b

        @staticmethod
        def _gelu(x):
            # Exact erf-based GELU — matches PyTorch nn.GELU default
            return x * 0.5 * (1.0 + tf.math.erf(x / tf.cast(tf.sqrt(2.0), x.dtype)))

        @tf.function(input_signature=[
            tf.TensorSpec([None, MAX_LEN], tf.int32, name="input_ids"),
            tf.TensorSpec([None, MAX_LEN], tf.int32, name="attention_mask"),
        ])
        def __call__(self, input_ids, attention_mask):
            B = tf.shape(input_ids)[0]

            # Embeddings
            positions = tf.range(MAX_LEN)
            x = (tf.gather(self.word_emb, input_ids)
                 + tf.gather(self.pos_emb, positions))
            x = self._ln(x, self.emb_g, self.emb_b)

            # Additive attention mask: 0→attend, 1→ignore (-10 000)
            mask = tf.reshape(
                (1.0 - tf.cast(attention_mask, tf.float32)) * -10000.0,
                [B, 1, 1, MAX_LEN],
            )

            HEAD_DIM_F = tf.cast(HIDDEN // N_HEADS, tf.float32)

            for lyr in self.lyr:
                # Multi-head self-attention
                Q = tf.matmul(x, lyr["q_w"]) + lyr["q_b"]
                K = tf.matmul(x, lyr["k_w"]) + lyr["k_b"]
                V = tf.matmul(x, lyr["v_w"]) + lyr["v_b"]

                reshape_heads = lambda t: tf.transpose(
                    tf.reshape(t, [B, MAX_LEN, N_HEADS, HIDDEN // N_HEADS]),
                    [0, 2, 1, 3])
                Q, K, V = reshape_heads(Q), reshape_heads(K), reshape_heads(V)

                scores = tf.matmul(Q, K, transpose_b=True) * HEAD_DIM_F ** -0.5
                attn   = tf.nn.softmax(scores + mask, axis=-1)
                ctx    = tf.reshape(
                    tf.transpose(tf.matmul(attn, V), [0, 2, 1, 3]),
                    [B, MAX_LEN, HIDDEN])
                ctx = tf.matmul(ctx, lyr["o_w"]) + lyr["o_b"]

                x = self._ln(x + ctx, lyr["sa_g"], lyr["sa_b"])

                # FFN (GELU)
                ffn = self._gelu(tf.matmul(x, lyr["f1_w"]) + lyr["f1_b"])
                ffn = tf.matmul(ffn, lyr["f2_w"]) + lyr["f2_b"]
                x   = self._ln(x + ffn, lyr["on_g"], lyr["on_b"])

            # [CLS] token → classifier
            cls = tf.nn.relu(tf.matmul(x[:, 0, :], self.pre_w) + self.pre_b)
            return {"probabilities": tf.nn.softmax(
                tf.matmul(cls, self.cls_w) + self.cls_b, axis=-1)}

    serve_mod = DistilBertModule()
    print(f"      ✓ {len(serve_mod.variables)} tf.Variable tensors loaded")

    # sanity-check: compare PyTorch vs TF probabilities
    _enc = tokenizer("mtn airtime recharge 500", max_length=MAX_LEN,
                     padding="max_length", truncation=True, return_tensors="pt")
    with torch.no_grad():
        _pt_logits = pt_model(**_enc).logits.numpy()
    _pt_probs = np.exp(_pt_logits) / np.exp(_pt_logits).sum(axis=-1, keepdims=True)
    _tf_probs = serve_mod(
        tf.cast(tf.constant(_enc["input_ids"].numpy()),     tf.int32),
        tf.cast(tf.constant(_enc["attention_mask"].numpy()), tf.int32),
    )["probabilities"].numpy()
    max_diff = float(np.abs(_pt_probs - _tf_probs).max())
    print(f"      ✓ Max PyTorch vs TF output diff: {max_diff:.6f}"
          + ("  ← outputs match" if max_diff < 0.01 else "  ⚠ mismatch — check weight mapping"))
    _dummy = tf.zeros([1, MAX_LEN], tf.int32)

    # ── SavedModel → TF.js ────────────────────────────────────────────────────
    tfjs_dir = os.path.join(out_dir, "tfjs")
    sm_dir   = os.path.join(out_dir, "_savedmodel")
    os.makedirs(sm_dir, exist_ok=True)
    converted = False

    try:
        print("[3/4] Saving TF SavedModel...")
        tf.saved_model.save(
            serve_mod, sm_dir,
            signatures={"serving_default": serve_mod.__call__},
        )
        print(f"      ✓ SavedModel -> {sm_dir}")
        print(f"[3/4] Converting to TF.js {'(quantised)' if quantise else ''}...")
        _tfjs_convert(sm_dir, tfjs_dir, quantise, is_keras_file=False)
        converted = True
        print(f"      ✓ TF.js model -> {tfjs_dir}")
    except Exception as export_err:
        quantise_flag = "--quantize_uint8 " if quantise else ""
        raise RuntimeError(
            f"\n{'='*60}\n"
            f"SavedModel {'saved' if os.path.exists(os.path.join(sm_dir, 'saved_model.pb')) else 'FAILED'}.\n"
            f"Your SavedModel is at:\n"
            f"  {sm_dir}\n\n"
            f"Convert manually from a clean venv:\n\n"
            f"  python3 -m venv /tmp/tfjs_env\n"
            f"  /tmp/tfjs_env/bin/pip install tensorflowjs tensorflow --quiet\n\n"
            f"  /tmp/tfjs_env/bin/tensorflowjs_converter \\\n"
            f"    --input_format=tf_saved_model \\\n"
            f"    --output_format=tfjs_graph_model \\\n"
            f"    --signature_name=serving_default \\\n"
            f"    --saved_model_tags=serve \\\n"
            f"    {quantise_flag}\\\n"
            f"    {sm_dir} \\\n"
            f"    {tfjs_dir}\n"
            f"{'='*60}\n\n"
            f"Original error: {export_err}"
        ) from export_err

    if not converted:
        raise RuntimeError("TF.js conversion failed — see SavedModel fallback above.")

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
        "max_len": MAX_LEN,
    })


def export_bilstm(checkpoint, out_dir, quantise):
    """
    Export the fine-tuned BiLSTM to TF.js.

    The Keras Functional API produces _DictWrapper objects that TF2's
    checkpoint serialiser cannot traverse, causing the error:
      TypeError: this __dict__ descriptor does not support '_DictWrapper' objects

    The fix is to build the Keras model as a subclassed Model instead of
    using the Functional API. Subclassed models store weights as plain Python
    attributes, which both TF2 and Keras 3 can serialise without conflict.
    We then call model.export() — Keras 3's own SavedModel writer — which
    bypasses TF2's checkpoint traversal entirely.
    """
    _patch_tfjs_imports()   # must run before TF import to stub jax on numpy<2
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

    print("[2/4] Building subclassed Keras BiLSTM...")

    # Build as a subclassed Model — avoids the _DictWrapper serialisation issue
    # that the Functional API triggers in mixed TF2 + Keras 3 environments.
    class KerasBiLSTM(tf.keras.Model):
        def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, **kwargs):
            super().__init__(**kwargs)
            self.embedding = tf.keras.layers.Embedding(
                vocab_size, embed_dim, mask_zero=False, name="embedding")
            self.bilstm_layers = [
                tf.keras.layers.Bidirectional(
                    tf.keras.layers.LSTM(hidden_dim, return_sequences=True),
                    name=f"bilstm_{i}",
                )
                for i in range(num_layers)
            ]
            self.fc1          = tf.keras.layers.Dense(128, activation="relu",     name="fc1")
            self.output_layer = tf.keras.layers.Dense(num_classes, activation="softmax", name="output")

        # No @tf.function here — model.export() will trace the serving_fn below instead.
        # Decorating call() confuses model.export() because it tries to call it with
        # only input_ids and doesn't know about attention_mask.
        def call(self, input_ids, attention_mask, training=False):
            x = self.embedding(input_ids)
            for layer in self.bilstm_layers:
                x = layer(x, training=training)
            mf     = tf.cast(tf.expand_dims(attention_mask, -1), tf.float32)
            summed = tf.reduce_sum(x * mf, axis=1)
            count  = tf.maximum(tf.reduce_sum(mf, axis=1), 1e-9)
            x      = self.fc1(summed / count)
            return self.output_layer(x)

    tf_model = KerasBiLSTM(
        vocab_size  = len(vocab),
        embed_dim   = cfg["embed_dim"],
        hidden_dim  = cfg["hidden_dim"],
        num_layers  = cfg["num_layers"],
        num_classes = len(CATEGORIES),
    )

    # Warm-up pass — initialises all weights before we copy PyTorch values in
    dummy_ids  = tf.zeros([1, BILSTM_MAX_LEN], dtype=tf.int32)
    dummy_mask = tf.ones( [1, BILSTM_MAX_LEN], dtype=tf.int32)
    _ = tf_model(dummy_ids, dummy_mask)
    print(f"      ✓ Keras model built ({tf_model.count_params():,} parameters)")

    print("[2/4] Copying weights PyTorch -> Keras...")
    with torch.no_grad():
        # Embedding
        tf_model.get_layer("embedding").set_weights(
            [pt_model.embedding.weight.numpy()])

        # BiLSTM layers — PyTorch stores all layer weights as flat attributes
        # weight_ih_l0, weight_ih_l1, weight_ih_l0_reverse, weight_ih_l1_reverse ...
        for i in range(cfg["num_layers"]):
            bidi = tf_model.get_layer(f"bilstm_{i}")
            lstm = pt_model.lstm
            Wif = getattr(lstm, f"weight_ih_l{i}").numpy()
            Whf = getattr(lstm, f"weight_hh_l{i}").numpy()
            bf  = (getattr(lstm, f"bias_ih_l{i}").numpy() +
                   getattr(lstm, f"bias_hh_l{i}").numpy())
            Wib = getattr(lstm, f"weight_ih_l{i}_reverse").numpy()
            Whb = getattr(lstm, f"weight_hh_l{i}_reverse").numpy()
            bb  = (getattr(lstm, f"bias_ih_l{i}_reverse").numpy() +
                   getattr(lstm, f"bias_hh_l{i}_reverse").numpy())
            # TF Dense weights are (in, out); PyTorch Linear are (out, in) → transpose
            bidi.forward_layer.set_weights([Wif.T, Whf.T, bf])
            bidi.backward_layer.set_weights([Wib.T, Whb.T, bb])

        # Classifier head
        W1, b1 = pt_model.classifier[0].weight.numpy(), pt_model.classifier[0].bias.numpy()
        W2, b2 = pt_model.classifier[3].weight.numpy(), pt_model.classifier[3].bias.numpy()
        tf_model.get_layer("fc1").set_weights([W1.T, b1])
        tf_model.get_layer("output").set_weights([W2.T, b2])

    print("      ✓ Weights transferred")

    # Verify output shape before exporting
    test_out = tf_model(dummy_ids, dummy_mask)
    assert test_out.shape == (1, len(CATEGORIES)), f"Unexpected output shape: {test_out.shape}"
    print(f"      ✓ Output shape verified: {test_out.shape}")

    tfjs_dir = os.path.join(out_dir, "tfjs")

    # Save the SavedModel to a persistent location so that if the
    # tensorflowjs conversion step fails due to environment issues,
    # you can convert it manually from a clean venv (see instructions below).
    sm_dir = os.path.join(out_dir, "_savedmodel")
    os.makedirs(sm_dir, exist_ok=True)

    # Strategy: extract weights from Keras into a pure tf.Module,
    # re-implement the forward pass using only raw TF ops (no Keras layers),
    # then save that module. This completely avoids all Keras internal objects.
    #
    # Why: tf.saved_model.save traverses the object graph of whatever you
    # pass it. Keras 3 wraps layer collections in _DictWrapper objects that
    # TF2 cannot handle. A pure tf.Module with tf.Variable attributes has
    # no such wrappers — TF2 can traverse and serialise it cleanly.

    print("[3/4] Extracting weights into pure tf.Module...")

    class PureTFBiLSTM(tf.Module):
        """
        Pure TF implementation of the BiLSTM — no Keras layers.
        Holds weights as plain tf.Variable attributes.
        """
        def __init__(self, keras_model, vocab_size, embed_dim,
                     hidden_dim, num_layers, num_classes):
            super().__init__(name="smartspend_bilstm")

            # Copy embedding weights
            emb_w = keras_model.get_layer("embedding").get_weights()[0]
            self.emb_w = tf.Variable(emb_w, trainable=False, name="emb_w")

            # Copy BiLSTM weights for each layer
            self.lstm_weights = []
            for i in range(num_layers):
                fwd = keras_model.get_layer(f"bilstm_{i}").forward_layer.get_weights()
                bwd = keras_model.get_layer(f"bilstm_{i}").backward_layer.get_weights()
                self.lstm_weights.append({
                    "fwd_W": tf.Variable(fwd[0], trainable=False, name=f"l{i}_fwd_W"),
                    "fwd_U": tf.Variable(fwd[1], trainable=False, name=f"l{i}_fwd_U"),
                    "fwd_b": tf.Variable(fwd[2], trainable=False, name=f"l{i}_fwd_b"),
                    "bwd_W": tf.Variable(bwd[0], trainable=False, name=f"l{i}_bwd_W"),
                    "bwd_U": tf.Variable(bwd[1], trainable=False, name=f"l{i}_bwd_U"),
                    "bwd_b": tf.Variable(bwd[2], trainable=False, name=f"l{i}_bwd_b"),
                })

            # Copy classifier head weights
            fc1_w, fc1_b = keras_model.get_layer("fc1").get_weights()
            out_w, out_b = keras_model.get_layer("output").get_weights()
            self.fc1_w = tf.Variable(fc1_w, trainable=False, name="fc1_w")
            self.fc1_b = tf.Variable(fc1_b, trainable=False, name="fc1_b")
            self.out_w = tf.Variable(out_w, trainable=False, name="out_w")
            self.out_b = tf.Variable(out_b, trainable=False, name="out_b")

            self._hidden_dim  = hidden_dim
            self._num_layers  = num_layers

        @staticmethod
        def _lstm_step(x_t, h, c, W, U, b):
            """Single LSTM step using raw TF ops."""
            z    = tf.matmul(x_t, W) + tf.matmul(h, U) + b
            H    = W.shape[1] // 4
            i_   = tf.sigmoid(z[:, :H])
            f_   = tf.sigmoid(z[:, H:2*H])
            g_   = tf.tanh(  z[:, 2*H:3*H])
            o_   = tf.sigmoid(z[:, 3*H:])
            c_   = f_ * c + i_ * g_
            h_   = o_ * tf.tanh(c_)
            return h_, c_

        @tf.function(input_signature=[
            tf.TensorSpec([None, BILSTM_MAX_LEN], tf.int32, name="input_ids"),
            tf.TensorSpec([None, BILSTM_MAX_LEN], tf.int32, name="attention_mask"),
        ])
        def __call__(self, input_ids, attention_mask):
            B   = tf.shape(input_ids)[0]
            T   = BILSTM_MAX_LEN

            # Embedding lookup
            x = tf.gather(self.emb_w, input_ids)          # (B, T, E)

            # BiLSTM layers
            for lw in self.lstm_weights:
                H = self._hidden_dim
                # Forward pass
                h_f = tf.zeros([B, H], dtype=tf.float32)
                c_f = tf.zeros([B, H], dtype=tf.float32)
                fwd_outs = []
                for t in range(T):
                    h_f, c_f = self._lstm_step(
                        x[:, t, :], h_f, c_f,
                        lw["fwd_W"], lw["fwd_U"], lw["fwd_b"])
                    fwd_outs.append(h_f)

                # Backward pass
                h_b = tf.zeros([B, H], dtype=tf.float32)
                c_b = tf.zeros([B, H], dtype=tf.float32)
                bwd_outs = [None] * T
                for t in reversed(range(T)):
                    h_b, c_b = self._lstm_step(
                        x[:, t, :], h_b, c_b,
                        lw["bwd_W"], lw["bwd_U"], lw["bwd_b"])
                    bwd_outs[t] = h_b

                fwd_seq = tf.stack(fwd_outs, axis=1)       # (B, T, H)
                bwd_seq = tf.stack(bwd_outs, axis=1)       # (B, T, H)
                x       = tf.concat([fwd_seq, bwd_seq], axis=-1)  # (B, T, H*2)

            # Masked mean pool
            mf     = tf.cast(tf.expand_dims(attention_mask, -1), tf.float32)
            summed = tf.reduce_sum(x * mf, axis=1)
            count  = tf.maximum(tf.reduce_sum(mf, axis=1), 1e-9)
            pooled = summed / count

            # Classifier
            h   = tf.nn.relu(tf.matmul(pooled, self.fc1_w) + self.fc1_b)
            out = tf.nn.softmax(tf.matmul(h, self.out_w) + self.out_b)
            return {"probabilities": out}

    pure_module = PureTFBiLSTM(
        keras_model = tf_model,
        vocab_size  = len(vocab),
        embed_dim   = cfg["embed_dim"],
        hidden_dim  = cfg["hidden_dim"],
        num_layers  = cfg["num_layers"],
        num_classes = len(CATEGORIES),
    )

    # Verify the pure module produces the same output as the Keras model
    test_out_keras = tf_model(dummy_ids, dummy_mask, training=False)
    test_out_pure  = pure_module(dummy_ids, dummy_mask)["probabilities"]
    max_diff = float(tf.reduce_max(tf.abs(test_out_keras - test_out_pure)))
    print(f"      ✓ Max weight diff Keras vs pure TF: {max_diff:.6f}")
    if max_diff > 0.01:
        print("      ⚠ Outputs differ — weight copy may have an issue")

    print("[3/4] Saving pure tf.Module via tf.saved_model.save()...")
    tf.saved_model.save(
        pure_module,
        sm_dir,
        signatures={"serving_default": pure_module.__call__},
    )
    print(f"      ✓ SavedModel written -> {sm_dir}")

    print(f"[3/4] Converting to TF.js {'(quantised)' if quantise else ''}...")
    try:
        _tfjs_convert(sm_dir, tfjs_dir, quantise, is_keras_file=False)
    except Exception as conv_err:
        quantise_flag = "--quantize_uint8 " if quantise else ""
        raise RuntimeError(
            f"\n{'='*60}\n"
            f"SavedModel export succeeded but TF.js conversion failed.\n"
            f"Your SavedModel is saved at:\n"
            f"  {sm_dir}\n\n"
            f"Convert it manually from a clean environment:\n\n"
            f"  # Create a clean venv with only tensorflowjs\n"
            f"  python3 -m venv /tmp/tfjs_env\n"
            f"  /tmp/tfjs_env/bin/pip install tensorflowjs tensorflow --quiet\n\n"
            f"  # Run the converter\n"
            f"  /tmp/tfjs_env/bin/tensorflowjs_converter \\\n"
            f"    --input_format=tf_saved_model \\\n"
            f"    --output_format=tfjs_graph_model \\\n"
            f"    --signature_name=serving_default \\\n"
            f"    --saved_model_tags=serve \\\n"
            f"    {quantise_flag}\\\n"
            f"    {sm_dir} \\\n"
            f"    {tfjs_dir}\n\n"
            f"  # Then continue with step 4 (vocab + config export):\n"
            f"  python -m src.training.export_tfjs --model bilstm {'--quantise ' if quantise else ''}--skip-conversion\n"
            f"{'='*60}\n\n"
            f"Original error: {conv_err}"
        ) from conv_err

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
    parser.add_argument("--skip-conversion", action="store_true",
                        help=(
                            "Skip the TF.js conversion step and only write vocab.json "
                            "and config.json. Use this after running tensorflowjs_converter "
                            "manually from a clean venv."
                        ))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("=" * 55)
    print("  SmartSpend AI -- Exporting model to TF.js")
    print("=" * 55)
    print(f"  Model      : {args.model}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Output     : {args.out}")
    print(f"  Quantise   : {args.quantise}")

    skip = getattr(args, "skip_conversion", False)

    if skip:
        # Only write vocab.json and config.json — the SavedModel and TF.js
        # conversion were done manually. Load the checkpoint just for vocab/config.
        print("  --skip-conversion: writing vocab and config only.")
        if args.model == "distilbert":
            from transformers import DistilBertTokenizerFast
            from src.config import CONFIDENCE_THRESHOLD
            import json
            tokenizer = DistilBertTokenizerFast.from_pretrained(args.checkpoint)
            vocab = tokenizer.get_vocab()
            with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
                json.dump(vocab, f, ensure_ascii=False)
            _write_config(args.out, "distilbert", args.quantise, {
                "cls_token_id": tokenizer.cls_token_id,
                "sep_token_id": tokenizer.sep_token_id,
                "pad_token_id": tokenizer.pad_token_id,
                "unk_token_id": tokenizer.unk_token_id,
                "max_len": 64,
            })
        else:
            import json
            from src.models.bilstm_model import load_vocab
            vocab = load_vocab(os.path.join(args.checkpoint, "vocab.json"))
            with open(os.path.join(args.out, "vocab.json"), "w") as f:
                json.dump(vocab, f)
            _write_config(args.out, "bilstm", args.quantise, {
                "pad_token_id": vocab.get("<PAD>", 0),
                "unk_token_id": vocab.get("<UNK>", 1),
                "cls_token_id": None,
                "sep_token_id": None,
                "max_len": BILSTM_MAX_LEN,
            })
        print(f"\n  ✓ vocab.json and config.json written to {args.out}/")
        return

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
