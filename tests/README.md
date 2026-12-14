# Tests & Kernel Benchmarks (`tests/`)

Run the pytest unit test suite from the repository root:

```bash
python -m pytest -q tests/ fake_quant/experiments/range_diagnostics/test_compute_range_factors.py
```

## Unit Tests

| File | Coverage |
| --- | --- |
| `test_naive_block_rotation.py` | Naive block rotation with per-token quantization against an explicit PyTorch reference. |
| `test_full_rotation_block_scale.py` | Full rotation followed by per-block scaling, plus full-vector equivalence. |
| `test_pbs_quant_regression.py` | Zero-block scale floor (`1e-9`) under PBS-int, GPTQ adaptive Cholesky damping, and vectorized pure-FP32 block-quant equivalence. |
| `test_perm_calib_equivalence.py` | Function preservation of permutation calibration forward pass. |
| `test_perm_stats_equivalence.py` | Streaming statistics equivalence for MassDiff / Zigzag calibration. |
| `test_qwen3_fake_quant.py` | Qwen3 norm replacement, rotation, fake quantization, and calibration smoke tests. |
| `test_tbs_int_quant.py` | Fused block-128 Hadamard + INT4 quantization + packing CUDA kernel vs. PyTorch reference. |
| `test_tbs_int4_gemv.py` | Small-$M$ INT4 GeMV CUDA kernel vs. FP64 and QuaRot references. |
| `test_w4a4_blockint_ref.py` | Shared INT4 packing and reference helpers imported by kernel tests and benchmarks. |

## Kernel Verification Scripts

Run these scripts directly on an Ampere (`sm_80`) GPU after building the CUDA extensions:

```bash
python tests/verify_w4a4_blockint.py
python tests/verify_w4a4_blockint_decode.py --no-perf
```

| File | Purpose |
| --- | --- |
| `verify_w4a4_blockint.py` | Functional verification (19 standard cases + 84 StreamK mid-block stress cases across $b \in \{128, 256, 512\}$). |
| `verify_w4a4_blockint_decode.py` | Decode GeMV correctness (14 cases) and latency comparison against CUTLASS and FP16. |

For Table 2 kernel microbenchmarks and end-to-end serving benchmarks, see `e2e/tests/` and `scripts/reproduce/run_speed_and_e2e.sh`.
