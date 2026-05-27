#!/usr/bin/env bash
# SmartSpend AI - data pipeline
# Runs all four data steps in sequence.
# Run this before training: bash scripts/run_pipeline.sh

set -e

echo ""
echo "======================================================="
echo "  SmartSpend AI -- Data Pipeline"
echo "======================================================="
echo ""

echo "-- Step 1: HuggingFace dataset (Electric Sheep Africa) --"
python -m src.data.source_huggingface
echo ""

echo "-- Step 2: Kaggle dataset (kennedyikeka) ----------------"
python -m src.data.source_kaggle
echo ""

echo "-- Step 3: Synthetic data (Faker) -----------------------"
python -m src.data.source_synthetic
echo ""

echo "-- Step 4: Merge, clean, balance, split -----------------"
python -m src.data.build_dataset
echo ""

echo "======================================================="
echo "  Pipeline complete."
echo "  Next: python -m src.training.train --model distilbert"
echo "======================================================="
echo ""
