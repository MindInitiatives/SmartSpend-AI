# SmartSpend AI - Custom NLP Categorisation Model

> Fine-tuned DistilBERT and BiLSTM models that automatically categorise Nigerian bank transaction descriptions into 13 spending categories. Trained on Nigerian-specific data, exported to TF.js for direct browser inference - no backend required.

---

## Categories

`Groceries` · `Food` · `Transport` · `Bills` · `Airtime` · `Health` · `Entertainment` · `Subscription` · `Services` · `Gift` · `Charity` · `Allowance` · `Others`

---

## Architecture

```
Data Pipeline (Python)
  ├── Electric Sheep Africa dataset (HuggingFace, 5M rows)
  ├── kennedyikeka Kaggle dataset (Nigerian mobile money transactions)
  └── Synthetic data generator (Faker, Nigerian merchant templates)
          ↓
  build_dataset.py → train.csv / val.csv / test.csv
          ↓
Model Fine-tuning (Python + PyTorch)
  ├── DistilBERT (distilbert-base-uncased) - 92-95% accuracy
  └── BiLSTM - 82-88% accuracy, 10MB, faster inference
          ↓
Export (Python)
  ├── export_tfjs.py  → browser inference via TF.js (this repo)
  └── export_onnx.py  → server inference via onnxruntime-node
          ↓
Deployment
  ├── smartspend-server    - Express + Python FastAPI sidecar (private)
  └── smartspend-browser   - TF.js, runs on device (open source)
```

---

## Quick Start

```bash
git clone https://github.com/MindInitiatives/SmartSpend-AI
cd smartspend-ai
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 1 - Build the dataset

```bash
# Download Kaggle dataset first
kaggle datasets download \
  -d kennedyikeka/synthetic-nigerian-mobile-money-transactions \
  -p data/raw/kaggle --unzip

# Run full data pipeline
bash scripts/run_pipeline.sh
```

### 2 - Fine-tune

```bash
# DistilBERT (recommended - use Google Colab T4 GPU)
python -m src.training.train --model distilbert

# BiLSTM (lighter - runs on CPU)
python -m src.training.train --model bilstm
```

### 3 - Evaluate

```bash
python -m src.training.evaluate --model distilbert
# → checkpoints/confusion_matrix.png
# → checkpoints/eval_report.txt
```

### 4 - Export for browser

```bash
python -m src.training.export_tfjs --model distilbert --quantise
# → model-export/tfjs/model.json + *.bin
# → model-export/vocab.json
# → model-export/config.json
```

---

## Project Structure

```
smartspend-ai/
│
├── src/
│   ├── config.py                   Single source of truth - all constants
│   │
│   ├── data/
│   │   ├── source_huggingface.py   Electric Sheep Africa dataset loader
│   │   ├── source_kaggle.py        kennedyikeka dataset loader
│   │   ├── source_synthetic.py     Faker-based synthetic data generator
│   │   └── build_dataset.py        Merge + clean + balance + split
│   │
│   ├── utils/
│   │   ├── text_cleaner.py         Nigerian bank statement noise removal
│   │   └── label_mapper.py         MCC codes + keywords → 13 categories
│   │
│   ├── models/
│   │   ├── distilbert_model.py     DistilBERT architecture + Dataset class
│   │   └── bilstm_model.py         BiLSTM architecture + vocab builder
│   │
│   └── training/
│       ├── train.py                Fine-tuning loop (both models)
│       ├── evaluate.py             Confusion matrix + per-class F1
│       ├── export_tfjs.py          Export fine-tuned model → TF.js
│       └── export_onnx.py          Export fine-tuned model → ONNX
│
├── data/
│   ├── raw/kaggle/                 Place downloaded Kaggle CSVs here
│   ├── processed/                  train.csv, val.csv, test.csv (generated)
│   └── synthetic/                  Synthetic rows (generated)
│
├── checkpoints/                    Saved weights during training
│   └── best/                       Best checkpoint by val accuracy
│
├── model-export/                   TF.js export for browser deployment
│   ├── tfjs/model.json
│   ├── tfjs/*.bin
│   ├── vocab.json
│   └── config.json
│
├── scripts/
│   └── run_pipeline.sh             Runs data pipeline end-to-end
│
├── requirements.txt
└── README.md
```

---

## Model Comparison

| | DistilBERT | BiLSTM |
|---|---|---|
| Accuracy | ~92-95% | ~82-88% |
| Model size | ~260 MB (67 MB quantised) | ~10 MB |
| Inference (CPU) | ~20-80ms | ~2-8ms |
| Training time | ~30 min (T4 GPU) | ~5 min (CPU) |
| Best for | Production accuracy | Edge / mobile / low-latency |

---

## Dataset Sources

| Source | Rows | Type |
|---|---|---|
| [Electric Sheep Africa](https://huggingface.co/datasets/electricsheepafrica/nigerian-banking-retail-transactions) | 5M | Nigerian retail banking (synthetic) |
| [kennedyikeka/synthetic-nigerian-mobile-money-transactions](https://www.kaggle.com/datasets/kennedyikeka/synthetic-nigerian-mobile-money-transactions) | - | Nigerian mobile money (synthetic) |
| Faker synthetic generator | ~5,600 | Thin class padding |

---

## License

MIT - model weights, training code, and browser package are all open source.
