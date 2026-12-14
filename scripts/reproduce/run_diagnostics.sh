#!/usr/bin/env bash
# Reproduce Figure 3 (range-factor diagnostics) and the surrogate-vs-measured
# activation distortion correlation (Pearson 0.993 / Spearman 0.955).
#
# Usage:
#   bash scripts/reproduce/run_diagnostics.sh [MODEL_PATH_OR_HF_ID]

set -euo pipefail

MODEL="${1:-meta-llama/Llama-3.1-8B}"
OUT_DIR="${OUT_DIR:-results/diagnostics}"
PYTHON="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ "$OUT_DIR" == /* ]]; then
  OUT_PATH="$OUT_DIR"
else
  OUT_PATH="$ROOT/$OUT_DIR"
fi
mkdir -p "$OUT_PATH"

echo "[1/2] Collecting range-factor diagnostics (R_full, R_worst, R_avg)..."
"$PYTHON" "$ROOT/fake_quant/experiments/range_diagnostics/collect.py" \
  --model "$MODEL" --dataset wikitext2 --nsamples 64 --seqlen 2048 \
  --block_size 128 --seed 0 --device cuda:0 \
  --output "$OUT_PATH/range_wikitext2.npz"

echo "[2/2] Collecting surrogate vs measured INT4 output error..."
"$PYTHON" "$ROOT/fake_quant/experiments/range_diagnostics/collect_distortion.py" \
  --model "$MODEL" --dataset wikitext2 --nsamples 64 --seqlen 2048 \
  --block_size 128 --seed 0 --device cuda:0 \
  --output "$OUT_PATH/distortion_wikitext2.npz"

echo "[Done] Diagnostics saved to $OUT_PATH/"
