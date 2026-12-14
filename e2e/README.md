# End-to-End Real INT4 Inference (`e2e/`)

End-to-end W4A4KV16 quantized inference for Llama and Mistral models, comparing QuaRot and **PBS-int** (CLI flag `--method tbs` for internal module compatibility):

| Method (`--method`) | `down_proj` rotation | Activation quantization | `down_proj` GEMM kernel |
| --- | --- | --- | --- |
| `quarot` | Full Hadamard (`intermediate_size`) | Per-token INT4 | `e2e.quarot._CUDA.matmul` (CUTLASS INT4) |
| `tbs` (**PBS-int**) | Block Hadamard (`b=128`) | Per-(token, block) INT4 + INT16 ratio | `tbsgemm_ops.tbsgemm_w4a4_blockint` |

The remaining six projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `gate_proj`) are shared across both methods (per-token symmetric INT4 via `Linear4bit`). **PBS-int** modifies only `down_proj`. KV cache remains FP16 (`W4A4KV16`).

## Layout

```text
e2e/
├── quantize_llama_checkpoint.py   # Pack real INT4 checkpoints (Llama & Mistral, RTN or GPTQ)
├── checkpoint_utils/              # Offline LayerNorm fusion, Hadamard rotation, GPTQ/RTN
├── quantized_llama/               # Quantized HuggingFace Llama & Mistral runtime models
├── quarot/                        # Bundled QuaRot Python layers & CUDA kernels (e2e.quarot._CUDA)
├── tbs/nn.py                      # TbsIntDownProj module (fused block Hadamard + PBS-int GEMM)
└── tests/                         # Kernel microbenchmarks, prefill TTFT, CUDA-Graph decode TPOT, peak memory
```

## Pack a Quantized Checkpoint

```bash
# QuaRot baseline (RTN with weight clipping):
python -m e2e.quantize_llama_checkpoint \
    --pretrained_path_or_name meta-llama/Llama-3.1-8B-Instruct \
    --save_path ./ckpts/llama31_8b_quarot \
    --method quarot --w_rtn --w_clip --seed 0

# PBS-int (block size b=128, R=1023, RTN with weight clipping):
python -m e2e.quantize_llama_checkpoint \
    --pretrained_path_or_name meta-llama/Llama-3.1-8B-Instruct \
    --save_path ./ckpts/llama31_8b_pbsint \
    --method tbs --w_rtn --w_clip --seed 0
```

Omit `--w_rtn` and pass `--cal_dataset c4 --nsamples 128` (and optional `--c4_data_dir /path/to/c4`) to pack GPTQ checkpoints.

## Load and Run a Saved Checkpoint

```python
import torch
from e2e.quantized_llama.modeling_llama import QuarotLlamaConfig, QuarotLlamaForCausalLM

config = QuarotLlamaConfig.from_pretrained("./ckpts/llama31_8b_pbsint")
config._attn_implementation = "sdpa"
model = QuarotLlamaForCausalLM.from_pretrained(
    "./ckpts/llama31_8b_pbsint", config=config, torch_dtype=torch.float16
).cuda()
```

For Mistral models, use `QuarotMistralConfig` and `QuarotMistralForCausalLM` from `e2e.quantized_llama.modeling_mistral`.

## Benchmarks

See `scripts/reproduce/run_speed_and_e2e.sh` for full reproduction of Table 2 (`bench_down_proj.py`), prefill TTFT (`bench_prefill_batch_sweep.py`), CUDA-Graph decode TPOT (`bench_decode_big_batch.py`), and isolated peak memory (`bench_peak_memory.py`).
