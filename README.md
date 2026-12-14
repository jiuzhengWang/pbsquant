# PBS: Efficient W4A4 Rotation-Based LLM Quantization via Per-Block Activation Scaling

Official PyTorch and CUDA implementation of **PBS (Per-Block Scaling)** (AAAI 2027).

> **Authors:** Jiuzheng Wang, Yijun Tan, Wenzheng Zhang, Xiaoying Bai
>
> **Extended Paper (with Full Appendices):** [paper/PBS_extended.pdf](paper/PBS_extended.pdf)

---

## Overview

Rotation-based W4A4 post-training quantization (e.g., QuaRot) fuses most Hadamard rotations offline into weights, but retains a costly online full-vector Hadamard transform ($\mathcal{O}(d\log d)$) before the FFN `down_proj`. Replacing it with a cheaper block-diagonal Hadamard ($\mathcal{O}(d\log b)$) reintroduces inter-block range imbalance whenever all blocks share a single per-token activation scale.

**PBS** resolves this rotation–quantization interface directly by assigning an independent absmax scale to each rotated block, replacing the shared-scale worst-block penalty with a blockwise weighted average without any calibration-derived channel permutation. To run efficiently on NVIDIA Ampere INT4 tensor cores and CUDA cores, **PBS-int** encodes per-block scales as 10-bit integer ratios ($R=1023$) folded into the INT32 mainloop via IMAD, deferring all FP32 dequantization to the epilogue.

### Key Highlights (W4A4KV16, $b=128$, NVIDIA A800-SXM4-80GB)

- **Accuracy across 10 LLMs (Llama-3.1/3.2, Mistral-7B, Qwen3, Qwen2.5):** Under GPTQ, PBS / PBS-int achieves the lowest WikiText2 & C4 perplexity and highest 7-task zero-shot accuracy among evaluated training-free rotation-based PTQ methods on **10/10 models** (e.g., Qwen3-8B: `9.10 → 8.32` WikiText2, `64.3% → 66.4%` Avg Acc vs. QuaRot).
- **Kernel Speedup (Table 2):** Up to **$3.58\times$ decode** ($M \le 4$) and **$2.11\times$ prefill** ($M \ge 4096$) compute-only speedup over cuBLAS FP16; up to **$5.15\times$ decode** and **$1.43\times$ prefill** full-layer `down_proj` speedup over QuaRot-reference.
- **End-to-End Inference (Table 3):** On Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3, PBS-int delivers up to **$1.52\times$ prefill TTFT** and **$1.44\times$ decode TPOT** speedup over FP16 (up to **$1.60\times$** over QuaRot-reference), with **$2.77$–$3.40\times$** peak decode memory reduction at $B=1$.

---

## Repository Structure

```text
pbsquant/
├── fake_quant/                       # W4A4KV16 accuracy evaluation (RTN/GPTQ, PPL, lm-eval)
│   ├── main.py                       # Unified entry point for QuaRot / Naive / MassDiff / Zigzag / PBS / PBS-int
│   ├── calibrate_permutation.py      # Streaming channel-permutation calibration (MassDiff & Zigzag)
│   ├── quant_utils.py                # Per-block & integer-ratio quantizers (vectorized pure-FP32 simulation)
│   ├── rotation_utils.py             # Offline/online Hadamard rotations (Llama, Mistral, Qwen2.5, Qwen3)
│   └── experiments/range_diagnostics/# Figure 3 range-factor & surrogate-vs-measured distortion scripts
├── tbsgemm_ops/                      # Custom Ampere (SM80) CUDA extensions
│   ├── tbsgemm_w4a4_blockint/        # CUTLASS 2.x INT4 Tensor-Core GEMM (StreamK) + CUDA-core dp4a GeMV
│   ├── tbs_int_quant/                # Fused block-128 Hadamard + per-block absmax + INT16 ratio + INT4 pack
│   └── tbs_int4_gemv/                # Fused small-M INT4 GeMV for shared linear layers
├── e2e/                              # Real INT4 end-to-end inference, checkpoint packing, and benchmarks
│   ├── quantize_llama_checkpoint.py  # Offline rotation + RTN/GPTQ packing for Llama & Mistral
│   ├── tbs/nn.py                     # Deployed TbsIntDownProj module
│   ├── quarot/                       # Bundled QuaRot INT4 CUDA kernels & layers (no external quarot install)
│   ├── quantized_llama/              # Quantized Llama & Mistral HuggingFace runtime models
│   └── tests/                        # Table 2 (bench_down_proj) & Table 3 / Appendix Tables 10-11 E2E benchmarks
├── scripts/reproduce/                # Clean shell scripts reproducing all paper tables & figures
├── paper/PBS_extended.pdf            # Extended version of the AAAI 2027 paper with full appendices
├── tests/                            # 69 pytest unit tests + kernel correctness & StreamK stress verifiers
├── third_party/
│   ├── cutlass/                      # CUTLASS v3.5.0 fork with INT32 IMAD ratio-fold & StreamK mid-block fix
│   └── fast-hadamard-transform/      # Dao-AILab fast-hadamard-transform
├── setup.py                          # Builds all 4 CUDA extensions (SM80)
└── pyproject.toml
```

---

## Installation

### Requirements
- **GPU:** NVIDIA Ampere (`sm_80`, e.g., A100 / A800) for native INT4 MMA (`mma.sync.aligned.m16n8k64.s4`).
- **Software:** Linux, Python $\ge 3.11$, PyTorch $\ge 2.5$ (tested with PyTorch `2.10.0+cu128`), CUDA Toolkit matching your PyTorch CUDA version (e.g., **CUDA 12.8**), and GCC/G++ **11–13** (GCC 14+ is not supported by CUDA 12.8 `nvcc`).

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/jiuzhengWang/pbsquant.git
cd pbsquant
```

### 2. Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate

# Install PyTorch matching your CUDA toolkit, e.g. CUDA 12.8:
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Install runtime, evaluation, and test dependencies:
pip install -e ".[eval,dev]" --no-build-isolation --no-deps
pip install transformers accelerate datasets protobuf tqdm lm-eval scipy pytest
```

If `fast-hadamard-transform` is not pre-built for your PyTorch version, install it from the included submodule:
```bash
pip install --no-build-isolation ./third_party/fast-hadamard-transform
```

### 3. Build the 4 CUDA Extensions (SM80)

```bash
TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=8 python setup.py build_ext --inplace
```

> **Tip (systems with newer host GCC or CUDA 13):** Install a self-contained CUDA 12.8 + GCC 13 toolchain via conda (`conda create -n cu128 -c nvidia/label/cuda-12.8.1 -c conda-forge cuda-nvcc cuda-cudart-dev cuda-libraries-dev gxx_linux-64=13`), then build with:
> ```bash
> E=$HOME/miniforge3/envs/cu128
> CUDA_HOME=$E PATH=$E/bin:$PATH \
> CPATH=$E/targets/x86_64-linux/include LIBRARY_PATH=$E/targets/x86_64-linux/lib \
> CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ \
> TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=8 python setup.py build_ext --inplace
> ```

---

## Quick Verification

Run the kernel correctness suites and unit tests on an Ampere GPU:

```bash
# 1. CUTLASS prefill GEMM correctness (19 standard cases + 84 StreamK mid-block stress cases, max_diff=0)
python tests/verify_w4a4_blockint.py

# 2. CUDA-core decode GeMV correctness (14 cases)
python tests/verify_w4a4_blockint_decode.py --no-perf

# 3. Full Python & CUDA unit test suite (69 tests)
pytest -q tests/
```

---

## Reproducing Paper Results

### 1. Accuracy Tables (Table 1 GPTQ, Appendix RTN Tables, $2\times 2$, Block-Size, $R$-Sweep)

All accuracy experiments use uniform block size $b=128$, $R=1023$, W4A4KV16, `--w_clip`, `seed=0`, and $128 \times 2048$ C4 calibration (optional local C4 shards can be supplied via `C4_DATA_DIR`).

```bash
# Example: Llama-3.1-8B GPTQ (Table 1) — WikiText2, C4, and 7-task zero-shot accuracy
for METHOD in fp16 quarot naive massdiff zigzag pbs pbsint; do
  bash scripts/reproduce/run_accuracy.sh meta-llama/Llama-3.1-8B "$METHOD" gptq 128 1023
done

# RTN (Appendix Tables): pass `rtn` instead of `gptq`
bash scripts/reproduce/run_accuracy.sh meta-llama/Llama-3.1-8B pbsint rtn 128 1023

# 2x2 Ablation (Full rotation + per-block scaling):
bash scripts/reproduce/run_accuracy.sh meta-llama/Llama-3.1-8B fullblock gptq 128 1023

# Block-size ablation (Figure 2, PPL only):
for B in 32 64 128 256 512; do
  RUN_LMEVAL=0 bash scripts/reproduce/run_accuracy.sh meta-llama/Llama-3.1-8B pbsint gptq "$B" 1023
done

# Integer-ratio resolution R sweep:
for R in 31 63 127 255 511 1023; do
  RUN_LMEVAL=0 bash scripts/reproduce/run_accuracy.sh meta-llama/Llama-3.1-8B pbsint gptq 128 "$R"
done
```

### 2. Theory Validation (Figure 3 Range Factors & Distortion Correlation)

```bash
bash scripts/reproduce/run_diagnostics.sh meta-llama/Llama-3.1-8B
```

### 3. Kernel Microbenchmarks (Table 2) & End-to-End Inference (Table 3 / Appendix Tables 10–11)

```bash
# Runs Table 2 compute-only & full down_proj benchmarks, packs real INT4 checkpoints
# for Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3, and runs E2E prefill TTFT,
# CUDA-Graph decode TPOT (B=1..64), and isolated peak memory (B=1..64).
E2E_LLAMA_FP16=meta-llama/Llama-3.1-8B-Instruct \
E2E_MISTRAL_FP16=mistralai/Mistral-7B-Instruct-v0.3 \
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce/run_speed_and_e2e.sh
```

---

## Citation

If you find this code or paper useful in your research, please cite:

```bibtex
@inproceedings{wang2027pbs,
  title={{PBS}: Efficient {W4A4} Rotation-Based {LLM} Quantization via Per-Block Activation Scaling},
  author={Wang, Jiuzheng and Tan, Yijun and Zhang, Wenzheng and Bai, Xiaoying},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

## Acknowledgements

This codebase builds upon [QuaRot](https://github.com/spcl/QuaRot), [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass), [Fast Hadamard Transform](https://github.com/Dao-AILab/fast-hadamard-transform), and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## License

Released under the [MIT License](LICENSE).
