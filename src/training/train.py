"""
src/training/train.py
─────────────────────
SmartSpend AI - fine-tuning loop for DistilBERT and BiLSTM.

Run:
  python -m src.training.train --model distilbert
  python -m src.training.train --model bilstm
"""

import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from src.config import (
    DISTILBERT_CFG, BILSTM_CFG,
    PROCESSED_DIR, BEST_CKPT_DIR, CHECKPOINT_DIR,
)

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)


def run_epoch(model, loader, optimizer=None, scheduler=None,
              grad_clip=None, is_train=True, label_smoothing=0.0):
    model.train() if is_train else model.eval()
    total_loss = correct = total = 0
    loss_fn = (torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
               if label_smoothing > 0.0 and is_train else None)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if is_train else "val", leave=False):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out   = model(**batch)
            loss  = loss_fn(out.logits, batch["labels"]) if loss_fn is not None else out.loss

            if is_train:
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler:
                    scheduler.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            preds       = out.logits.argmax(-1)
            correct    += (preds == batch["labels"]).sum().item()
            total      += len(batch["labels"])

    return total_loss / len(loader), correct / total


def train(model, train_loader, val_loader, cfg, save_dir):
    optimizer = AdamW(model.parameters(), lr=cfg["lr"],
                      weight_decay=cfg.get("weight_decay", 0))
    scheduler = None
    if "warmup_frac" in cfg:
        total   = len(train_loader) * cfg["epochs"]
        warmup  = int(total * cfg["warmup_frac"])
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total)

    best_acc = 0.0
    log = []

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, optimizer, scheduler,
                                    cfg.get("grad_clip"), is_train=True,
                                    label_smoothing=cfg.get("label_smoothing", 0.0))
        vl_loss, vl_acc = run_epoch(model, val_loader, is_train=False)

        saved = ""
        if vl_acc > best_acc:
            best_acc = vl_acc
            os.makedirs(save_dir, exist_ok=True)
            if hasattr(model, "save_pretrained"):
                model.save_pretrained(save_dir)
            else:
                torch.save(model.state_dict(), os.path.join(save_dir, "bilstm.pt"))
            saved = "  <- saved"

        row = dict(epoch=epoch, train_loss=round(tr_loss,4), train_acc=round(tr_acc,4),
                   val_loss=round(vl_loss,4), val_acc=round(vl_acc,4))
        log.append(row)
        print(f"  Epoch {epoch:02d}/{cfg['epochs']}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}{saved}")

    return log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["distilbert","bilstm"], default="distilbert")
    args = parser.parse_args()

    print(f"\n  SmartSpend AI -- Fine-tuning {args.model.upper()}")
    print(f"  Device: {DEVICE}\n")

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    print(f"  Train: {len(train_df):,}  |  Val: {len(val_df):,}")

    if args.model == "distilbert":
        from src.models.distilbert_model import load_tokenizer, load_model, build_dataset
        cfg       = DISTILBERT_CFG
        tokenizer = load_tokenizer()
        model     = load_model().to(DEVICE)
        train_ds  = build_dataset(train_df, tokenizer)
        val_ds    = build_dataset(val_df,   tokenizer)
        os.makedirs(BEST_CKPT_DIR, exist_ok=True)
        tokenizer.save_pretrained(BEST_CKPT_DIR)

    else:
        from src.models.bilstm_model import (
            BiLSTMClassifier, build_vocab, save_vocab, build_dataset,
        )
        cfg   = BILSTM_CFG
        vocab = build_vocab(train_df["text"].tolist())
        print(f"  Vocab size: {len(vocab):,}")
        os.makedirs(BEST_CKPT_DIR, exist_ok=True)
        save_vocab(vocab, os.path.join(BEST_CKPT_DIR, "vocab.json"))
        model    = BiLSTMClassifier(vocab_size=len(vocab)).to(DEVICE)
        train_ds = build_dataset(train_df, vocab)
        val_ds   = build_dataset(val_df,   vocab)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                              shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"],
                              shuffle=False, num_workers=2)

    print(f"\n  Starting training ({cfg['epochs']} epochs)...\n")
    log = train(model, train_loader, val_loader, cfg, BEST_CKPT_DIR)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    pd.DataFrame(log).to_csv(os.path.join(CHECKPOINT_DIR, "training_log.csv"), index=False)

    print(f"\n  Best model   -> {BEST_CKPT_DIR}/")
    print(f"  Training log -> {CHECKPOINT_DIR}/training_log.csv")
    print(f"\nDone. Next: python -m src.training.evaluate --model {args.model}")


if __name__ == "__main__":
    main()
