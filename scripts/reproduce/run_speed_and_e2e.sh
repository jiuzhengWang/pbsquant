#!/usr/bin/env bash
# Reproduce Table 2 (kernel compute-only & full down_proj microbenchmarks)
# and Table 3 / Appendix Tables 10-11 (end-to-end prefill TTFT, CUDA-Graph decode
# TPOT, and isolated peak memory) on an NVIDIA Ampere (SM80) GPU.
#
# Usage:
#   E2E_LLAMA_FP16=/path/to/Llama-3.1-8B-Instruct \
#   E2E_MISTRAL_FP16=/path/to/Mistral-7B-Instruct-v0.3 \
#   CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce/run_speed_and_e2e.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
RAW_OUT_DIR="${OUT_DIR:-results/e2e}"
if [[ "$RAW_OUT_DIR" == /* ]]; then
  OUT_DIR="$RAW_OUT_DIR"
else
  OUT_DIR="$ROOT/$RAW_OUT_DIR"
fi
GPU="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$OUT_DIR" "$ROOT/ckpts/e2e"

cd "$ROOT"

echo "=== [1/5] Table 2: Kernel compute-only & full down_proj benchmarks ==="
"$PYTHON" -m e2e.tests.bench_down_proj \
  --shapes llama31_8b,mistral_7b,qwen3_8b,llama3_70b --ms 1,2,4 \
  --variants fp16_mat,fp16,quarot_bare,quarot_gemv_bare,quarot_ref,quarot,tbs_bare,tbs \
  --warmup 50 --n_trials 200 | tee "$OUT_DIR/table2_decode_4models.log"

"$PYTHON" -m e2e.tests.bench_down_proj \
  --shapes qwen3_32b --ms 1,2,4 \
  --variants fp16_mat,fp16,quarot_bare,quarot_gemv_bare,tbs_bare,tbs \
  --warmup 50 --n_trials 200 | tee "$OUT_DIR/table2_decode_qwen32b.log"

"$PYTHON" -m e2e.tests.bench_down_proj \
  --shapes llama31_8b,mistral_7b,qwen3_8b,llama3_70b --ms 4096,8192,16384 \
  --variants fp16_mat,fp16,quarot_bare,quarot_ref,quarot,tbs_bare,tbs \
  --warmup 20 --n_trials 100 | tee "$OUT_DIR/table2_prefill_4models.log"

"$PYTHON" -m e2e.tests.bench_down_proj \
  --shapes qwen3_32b --ms 4096,8192,16384 \
  --variants fp16_mat,fp16,quarot_bare,tbs_bare,tbs \
  --warmup 20 --n_trials 100 | tee "$OUT_DIR/table2_prefill_qwen32b.log"

LLAMA_FP16="${E2E_LLAMA_FP16:-meta-llama/Llama-3.1-8B-Instruct}"
MISTRAL_FP16="${E2E_MISTRAL_FP16:-mistralai/Mistral-7B-Instruct-v0.3}"

echo "=== [2/5] Building real INT4 RTN checkpoints (Llama & Mistral Instruct) ==="
for METHOD in tbs quarot; do
  if [[ ! -d "$ROOT/ckpts/e2e/llama31_8b_instruct/$METHOD" ]]; then
    "$PYTHON" -m e2e.quantize_llama_checkpoint \
      --pretrained_path_or_name "$LLAMA_FP16" \
      --save_path "$ROOT/ckpts/e2e/llama31_8b_instruct/$METHOD" \
      --method "$METHOD" --w_rtn --w_clip --seed 0
  fi
  if [[ ! -d "$ROOT/ckpts/e2e/mistral_7b_instruct_v03/$METHOD" ]]; then
    "$PYTHON" -m e2e.quantize_llama_checkpoint \
      --pretrained_path_or_name "$MISTRAL_FP16" \
      --save_path "$ROOT/ckpts/e2e/mistral_7b_instruct_v03/$METHOD" \
      --method "$METHOD" --w_rtn --w_clip --seed 0
  fi
done

echo "=== [3/5] E2E Prefill TTFT (8 (B, L) settings per model) ==="
PAIRS="1:512,1:1024,1:2048,1:4096,1:8192,4:512,8:512,8:2048"
"$PYTHON" -m e2e.tests.bench_prefill_batch_sweep \
  --fp16_model "$LLAMA_FP16" --quant_dir "$ROOT/ckpts/e2e/llama31_8b_instruct" \
  --methods fp16,quarot_ref,quarot,tbs --pairs "$PAIRS" --warmup 2 --n_trials 3 \
  | tee "$OUT_DIR/e2e_prefill_llama.log"

"$PYTHON" -m e2e.tests.bench_prefill_batch_sweep \
  --fp16_model "$MISTRAL_FP16" --quant_dir "$ROOT/ckpts/e2e/mistral_7b_instruct_v03" \
  --methods fp16,quarot_ref,quarot,tbs --pairs "$PAIRS" --warmup 2 --n_trials 3 \
  | tee "$OUT_DIR/e2e_prefill_mistral.log"

echo "=== [4/5] E2E Decode TPOT (CUDA Graph, B=1..64) ==="
E2E_LLAMA_FP16="$LLAMA_FP16" E2E_MISTRAL_FP16="$MISTRAL_FP16" \
  "$PYTHON" -m e2e.tests.bench_decode_big_batch \
  --methods fp16,quarot_ref,quarot,tbs --batches 1,4,8,16,32,64 --n_trials 3 \
  | tee "$OUT_DIR/e2e_decode_all.log"

echo "=== [5/5] Isolated Peak Memory (eager StaticCache, B=1..64) ==="
E2E_LLAMA_FP16="$LLAMA_FP16" E2E_MISTRAL_FP16="$MISTRAL_FP16" \
  "$PYTHON" -m e2e.tests.bench_peak_memory \
  --gpu "$GPU" --batches 1,4,8,16,32,64 \
  | tee "$OUT_DIR/e2e_peak_memory.log"

echo "=== All speed and memory benchmarks saved under $OUT_DIR ==="
