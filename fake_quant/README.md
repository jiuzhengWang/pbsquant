# Fake Quantization & Accuracy Evaluation (`fake_quant/`)

Unified W4A4KV16 evaluation code for perplexity (WikiText2, C4) and 7-task zero-shot accuracy (`lm-eval`: ARC-Challenge, ARC-Easy, HellaSwag, LAMBADA-OpenAI, LAMBADA-Standard, PIQA, WinoGrande) across **Llama-3.1/3.2**, **Mistral-7B**, **Qwen2.5**, and **Qwen3** models.

## Supported Methods (`main.py`)

All quantized methods use `--rotate --w_bits 4 --a_bits 4 --w_clip` (KV cache stays 16-bit by default). Add `--w_rtn` for RTN weight quantization, or `--cal_dataset c4 --nsamples 128` for GPTQ.

| Method | Extra Flags |
| --- | --- |
| **FP16/BF16** | *(omit `--rotate`, `--w_bits`, `--a_bits`)* |
| **QuaRot** | *(none)* |
| **Naive Block** | `--naive_block --naive_block_size 128` |
| **MassDiff / Zigzag** | `--permute --permute_fn {massdiff,zigzag} --permute_block_size 128 --load_perm_path <perm.pt>` |
| **PBS (FP scale)** | `--tbs --tbs_block_size 128` |
| **PBS-int ($R=1023$)** | `--tbs --tbs_block_size 128 --tbs_intratio --tbs_ratio_max 1023` |
| **Full/block ($2\times 2$)** | `--down_proj_a_groupsize 128` |

Permutation caches (`<perm.pt>`) for MassDiff / Zigzag are generated with `calibrate_permutation.py` (`--permute_block_size 128 --permute_nsamples 128 --cal_dataset c4 --save_path <perm.pt>`).

## Quick Example

Run from the `fake_quant/` directory:

```bash
cd fake_quant
python main.py \
    --model meta-llama/Llama-3.1-8B \
    --rotate --w_bits 4 --a_bits 4 --w_clip \
    --tbs --tbs_block_size 128 --tbs_intratio --tbs_ratio_max 1023 \
    --cal_dataset c4 --nsamples 128 --seed 0 --bsz 4 \
    --eval_datasets wikitext2 c4 \
    --lm_eval --tasks piqa hellaswag arc_easy arc_challenge winogrande lambada_openai lambada_standard \
    --lm_eval_batch_size 64
```

See `scripts/reproduce/run_accuracy.sh` for turnkey reproduction of all paper tables and ablations.
