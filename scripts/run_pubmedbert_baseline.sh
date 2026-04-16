#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/mnt/data/bc5cdr_code"
DATA_ROOT="/mnt/data/bc5cdr_outputs/all_pairs"
OUT_ROOT="/mnt/data/bc5cdr_runs/pubmedbert_baseline"

python "$PROJECT_ROOT/src/training/train_baseline.py" \
  --train-path "$DATA_ROOT/train_pairs.jsonl" \
  --dev-path "$DATA_ROOT/dev_pairs.jsonl" \
  --test-path "$DATA_ROOT/test_pairs.jsonl" \
  --output-dir "$OUT_ROOT" \
  --model-name "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext" \
  --epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 16 \
  --learning-rate 2e-5 \
  --max-length 512 \
  --patience 2
