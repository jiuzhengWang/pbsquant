"""Decode TPOT vs batch_size sweep using manual CUDA Graphs.

  - Models: Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3
  - Methods: selectable from fp16, quarot, quarot_ref, and tbs (PBS-int)
  - Decode: prompt_len=2048, n_new=128, with CUDA Graph across batch sizes

OOM at large B is logged ("OOM") rather than crashing.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from e2e.model_paths import E2E_MODELS
from e2e.tests.cuda_graph_decode import cuda_graph_decode


# Paths live in e2e/model_paths.py (env-overridable).
MODELS = E2E_MODELS

DECODE_PROMPT_LEN = 2048
DECODE_N_NEW = 128
DECODE_BATCHES = [1, 4, 8, 16, 32, 64, 128, 256]


def load_fp16(path: str):
    from transformers import AutoModelForCausalLM

    return (
        AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )


def load_quantized(ckpt_path: Path):
    saved = json.loads((ckpt_path / "config.json").read_text())
    if saved.get("model_type") in {"mistral", "mistral_quarot"}:
        from e2e.quantized_llama.modeling_mistral import (
            QuarotMistralConfig as C,
            QuarotMistralForCausalLM as M,
        )
    else:
        from e2e.quantized_llama.modeling_llama import (
            QuarotLlamaConfig as C,
            QuarotLlamaForCausalLM as M,
        )
    cfg = C.from_pretrained(ckpt_path)
    cfg._attn_implementation = "sdpa"
    return (
        M.from_pretrained(
            ckpt_path,
            config=cfg,
            torch_dtype=torch.float16,
        )
        .cuda()
        .eval()
    )


def free():
    gc.collect()
    torch.cuda.empty_cache()


def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


@torch.inference_mode()
def time_decode_or_oom(model, B, prompt_len, n_decode, n_trials):
    vocab = model.config.vocab_size
    try:
        torch.manual_seed(0)
        prompt = torch.randint(
            0, vocab, (B, prompt_len), dtype=torch.long, device="cuda"
        )
        times = []
        for _ in range(n_trials):
            _, total_ms = cuda_graph_decode(
                model,
                prompt,
                n_decode,
                max_seq_len=prompt_len + n_decode,
            )
            times.append(total_ms / n_decode)
        return median(times)
    except torch.cuda.OutOfMemoryError:
        free()
        return float("inf")
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            free()
            return float("inf")
        raise


def run_one_method(label, model, batches, n_trials):
    print(
        f"  {label} decode (prompt={DECODE_PROMPT_LEN}, "
        f"n_new={DECODE_N_NEW}, graph, trials={n_trials}):"
    )
    results = {}
    for B in batches:
        ms = time_decode_or_oom(
            model, B, DECODE_PROMPT_LEN, DECODE_N_NEW, n_trials
        )
        if ms == float("inf"):
            print(f"    B={B:>4}:  OOM")
        else:
            tput = 1000.0 / ms * B
            print(f"    B={B:>4}: {ms:>6.2f} ms/tok ({tput:>7.1f} tok/s aggregate)")
        results[B] = ms
        free()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="")
    parser.add_argument("--methods", default="fp16,quarot,tbs")
    parser.add_argument("--batches", default=",".join(str(b) for b in DECODE_BATCHES))
    parser.add_argument("--n_trials", type=int, default=3)
    args = parser.parse_args()

    batches = [int(x) for x in args.batches.split(",")]
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    assert set(methods) <= {"fp16", "quarot", "quarot_ref", "tbs"}

    selected = MODELS
    if args.models:
        wanted = {name.strip() for name in args.models.split(",")}
        selected = [model for model in MODELS if model["name"] in wanted]
    assert selected, "no models selected"

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"prompt_len={DECODE_PROMPT_LEN}, n_decode={DECODE_N_NEW}, with CUDA Graph")
    print(f"batches: {batches}; methods: {methods}; trials: {args.n_trials}")

    all_results = {}
    for spec in selected:
        print(f"\n{'═' * 78}\nModel: {spec['name']}\n{'═' * 78}")
        model_results = {}
        for method in methods:
            print(f"\nLoading {method} …")
            if method == "fp16":
                model = load_fp16(spec["fp16_path"])
            else:
                from e2e import quarot

                fused = method != "quarot_ref"
                quarot.nn.Linear4bit.use_fused_gemv = fused
                quarot.nn.Quantizer.use_fused = fused
                checkpoint_method = "quarot" if method == "quarot_ref" else method
                model = load_quantized(Path(spec["ckpt_dir"]) / checkpoint_method)
            model_results[method] = run_one_method(
                method, model, batches, args.n_trials
            )
            del model
            free()
        all_results[spec["name"]] = model_results
        print(
            "__BENCH_JSON__:"
            + json.dumps({"model": spec["name"], "decode": model_results})
        )

    print(f"\n\n{'═' * 78}\nSUMMARY · DECODE TPOT vs batch\n{'═' * 78}")
    for name, by_method in all_results.items():
        print(f"\n• {name}")
        print(f"  {'B':>4}" + "".join(f"  {method:>14}" for method in methods))
        for B in batches:
            row = f"  {B:>4}"
            for method in methods:
                ms = by_method[method].get(B, float("inf"))
                row += f"  {(f'{ms:.2f}' if ms < float('inf') else 'OOM'):>14}"
            print(row)
    print()


if __name__ == "__main__":
    main()
