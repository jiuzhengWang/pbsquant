#!/usr/bin/env bash
# Reproduce simulated W4A4KV16 accuracy experiments (Table 1 GPTQ, RTN tables,
# 2x2 ablation, block-size ablation, and R-sweep) from the AAAI-27 PBS paper.
#
# Usage:
#   bash scripts/reproduce/run_accuracy.sh <MODEL_PATH_OR_HF_ID> <METHOD> <WQ> [BLOCK_SIZE] [R]
#
# Arguments:
#   MODEL_PATH_OR_HF_ID : HuggingFace repo ID or local directory (e.g., meta-llama/Llama-3.1-8B)
#   METHOD              : fp16 | quarot | naive | massdiff | zigzag | pbs | pbsint | fullblock
#   WQ                  : gptq | rtn  (ignored for fp16)
#   BLOCK_SIZE          : default 128 (use 32/64/128/256/512 for Fig. 2 block-size ablation)
#   R                   : default 1023 (use 31/63/127/255/511/1023 for R-sweep with pbsint)
#
# Optional env vars:
#   C4_DATA_DIR         : local C4 root containing en/c4-train.00000-of-01024.json.gz
#                         and en/c4-validation.00000-of-00008.json.gz (omit to stream from HF)
#   OUT_DIR             : output directory for JSON results & permutations (default: results/accuracy)
#   RUN_LMEVAL          : 1 to run 7-task zero-shot evaluation, 0 for PPL only (default: 1)

set -euo pipefail

MODEL="${1:?Usage: $0 <MODEL> <METHOD> <WQ> [BLOCK_SIZE=128] [R=1023]}"
METHOD="${2:?Specify METHOD: fp16|quarot|naive|massdiff|zigzag|pbs|pbsint|fullblock}"
WQ="${3:-gptq}"
BLOCK_SIZE="${4:-128}"
R="${5:-1023}"
OUT_DIR="${OUT_DIR:-results/accuracy}"
RUN_LMEVAL="${RUN_LMEVAL:-1}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
TAG="$(basename "$MODEL")__${WQ}__${METHOD}__b${BLOCK_SIZE}__R${R}"
if [[ "$OUT_DIR" == /* ]]; then
  OUT_PATH="$OUT_DIR"
else
  OUT_PATH="$ROOT/$OUT_DIR"
fi
mkdir -p "$OUT_PATH"

EXTRA_C4=()
if [[ -n "${C4_DATA_DIR:-}" ]]; then
  EXTRA_C4=(--c4_data_dir "$C4_DATA_DIR")
fi

# Step 1: Calibrate channel permutation if running MassDiff or Zigzag
PERM_ARGS=()
if [[ "$METHOD" == "massdiff" || "$METHOD" == "zigzag" ]]; then
  PERM_FILE="$OUT_PATH/perm_$(basename "$MODEL")_b${BLOCK_SIZE}.pt"
  if [[ ! -f "$PERM_FILE" ]]; then
    echo "[1/2] Calibrating channel permutations -> $PERM_FILE"
    (cd "$ROOT/fake_quant" && "$PYTHON" calibrate_permutation.py \
      --model "$MODEL" --permute_block_size "$BLOCK_SIZE" \
      --cal_dataset c4 --permute_nsamples 128 --seed 0 \
      "${EXTRA_C4[@]}" --save_path "$PERM_FILE")
  fi
  PERM_ARGS=(--permute --permute_fn "$METHOD" --permute_block_size "$BLOCK_SIZE" --load_perm_path "$PERM_FILE")
fi

# Step 2: Run fake-quant evaluation (WikiText2 + C4 PPL, optional 7-task lm-eval)
CMD=(
  "$PYTHON" main.py
  --model "$MODEL"
  --seed 0
  --bsz 4
  --eval_datasets wikitext2 c4
  --save_name "$TAG"
  --results_json "$OUT_PATH/${TAG}.json"
  "${EXTRA_C4[@]}"
)

if [[ "$METHOD" != "fp16" ]]; then
  CMD+=(--rotate --w_bits 4 --a_bits 4 --w_clip)
  if [[ "$WQ" == "rtn" ]]; then
    CMD+=(--w_rtn)
  else
    CMD+=(--cal_dataset c4 --nsamples 128)
  fi
  case "$METHOD" in
    quarot)    ;;
    naive)     CMD+=(--naive_block --naive_block_size "$BLOCK_SIZE") ;;
    massdiff|zigzag) CMD+=("${PERM_ARGS[@]}") ;;
    pbs)       CMD+=(--tbs --tbs_block_size "$BLOCK_SIZE") ;;
    pbsint)    CMD+=(--tbs --tbs_block_size "$BLOCK_SIZE" --tbs_intratio --tbs_ratio_max "$R") ;;
    fullblock) CMD+=(--down_proj_a_groupsize "$BLOCK_SIZE") ;;
    *) echo "Unknown METHOD: $METHOD" >&2; exit 1 ;;
  esac
fi

if [[ "$RUN_LMEVAL" == "1" ]]; then
  CMD+=(
    --lm_eval
    --tasks piqa hellaswag arc_easy arc_challenge winogrande lambada_openai lambada_standard
    --lm_eval_batch_size 64
  )
fi

echo "[Run] ${CMD[*]}"
(cd "$ROOT/fake_quant" && "${CMD[@]}")
echo "[Done] Result saved to $OUT_PATH/${TAG}.json"
