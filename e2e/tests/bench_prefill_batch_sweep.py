"""Prefill sweep — TTFT vs (batch_size, seq_len), fp16 vs quarot vs tbs.

Sweeps the joint (B, L) space at common serving scenarios. Effective M of
the GEMM is B × L; the M-dim is what determines whether we're launch-bound
(low M) or compute-bound (high M).
"""

from __future__ import annotations

import argparse
import gc
from contextlib import contextmanager
from pathlib import Path

import torch

from e2e.model_paths import LLAMA_CKPT, LLAMA_FP16
import transformers


# (batch_size, seq_len) pairs to sweep.
DEFAULT_PAIRS = [
    (1, 128),
    (1, 512),
    (1, 2048),
    (2, 128),
    (2, 512),
    (2, 2048),
    (4, 128),
    (4, 512),
    (4, 2048),
    (8, 128),
    (8, 512),
    (8, 2048),
    (16, 128),
    (16, 512),
    (32, 128),
]


@contextmanager
def cuda_timed():
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    out = {"ms": None}
    try:
        yield out
    finally:
        e.record()
        torch.cuda.synchronize()
        out["ms"] = s.elapsed_time(e)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def load_fp16(path, attn_impl):
    return (
        transformers.AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.float16,
            attn_implementation=attn_impl,
        )
        .cuda()
        .eval()
    )


def load_quantized(ckpt_path, attn_impl):
    """Dispatch to the right Quarot* runtime model based on the saved config."""
    import json

    with (ckpt_path / "config.json").open() as f:
        saved_cfg = json.load(f)
    saved_type = saved_cfg.get("model_type", "llama_quarot")

    if saved_type in {"mistral", "mistral_quarot"}:
        from e2e.quantized_llama.modeling_mistral import (
            QuarotMistralConfig as ConfigCls,
            QuarotMistralForCausalLM as ModelCls,
        )
    else:
        from e2e.quantized_llama.modeling_llama import (
            QuarotLlamaConfig as ConfigCls,
            QuarotLlamaForCausalLM as ModelCls,
        )

    cfg = ConfigCls.from_pretrained(ckpt_path)
    cfg._attn_implementation = attn_impl
    return (
        ModelCls.from_pretrained(
            ckpt_path,
            config=cfg,
            torch_dtype=torch.float16,
        )
        .cuda()
        .eval()
    )


@torch.inference_mode()
def time_prefill(model, batch_size, seq_len, n_warmup=2, n_trials=3):
    vocab = model.config.vocab_size
    torch.manual_seed(0)
    input_ids = torch.randint(
        0, vocab, (batch_size, seq_len), dtype=torch.long, device="cuda"
    )
    for _ in range(n_warmup):
        _ = model(input_ids).logits

    times_ms = []
    for _ in range(n_trials):
        with cuda_timed() as t:
            _ = model(input_ids).logits
        times_ms.append(t["ms"])
    return median(times_ms)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fp16_model",
        default=LLAMA_FP16,
    )
    parser.add_argument("--quant_dir", default=LLAMA_CKPT)
    parser.add_argument("--methods", default="fp16,quarot,tbs")
    parser.add_argument("--attn_impl", default="sdpa")
    parser.add_argument("--pairs", default="")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--n_trials", type=int, default=3)
    args = parser.parse_args()

    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    quant_dir = Path(args.quant_dir).resolve()
    pairs = DEFAULT_PAIRS
    if args.pairs:
        pairs = [tuple(map(int, pair.split(":"))) for pair in args.pairs.split(",")]

    print(f"Bench: prefill TTFT, (batch × seq_len) sweep, attn={args.attn_impl}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"pairs={pairs}; warmup={args.warmup}; trials={args.n_trials}\n")

    results: dict[str, dict[tuple[int, int], float]] = {}
    for method in methods:
        print(f"━━━ Loading {method} ━━━")
        if method == "fp16":
            model = load_fp16(args.fp16_model, args.attn_impl)
        elif method in ("quarot", "quarot_ref", "tbs"):
            from e2e import quarot

            fused = method != "quarot_ref"
            quarot.nn.Linear4bit.use_fused_gemv = fused
            quarot.nn.Quantizer.use_fused = fused
            checkpoint_method = "quarot" if method == "quarot_ref" else method
            model = load_quantized(quant_dir / checkpoint_method, args.attn_impl)
        else:
            raise ValueError(method)

        method_res = {}
        for B, L in pairs:
            try:
                ms = time_prefill(
                    model, B, L, n_warmup=args.warmup, n_trials=args.n_trials
                )
                method_res[(B, L)] = ms
                print(f"  B={B:>2}, L={L:>5} (M={B * L:>5}): {ms:>8.1f} ms")
            except torch.cuda.OutOfMemoryError:
                method_res[(B, L)] = float("inf")
                print(f"  B={B:>2}, L={L:>5}: OOM")
            free()
        results[method] = method_res

        del model
        free()
        print()

    print("═" * 110)
    header = f"{'B':>3}  {'L':>5}  {'M=B·L':>7}"
    for method in methods:
        header += f"  {method:>10}"
    if "fp16" in results:
        for method in methods:
            if method != "fp16":
                header += f"  {method + '/fp16':>11}"
    print(header)
    print("─" * 110)

    fp16_results = results.get("fp16", {})
    for B, L in pairs:
        row = f"{B:>3}  {L:>5}  {B * L:>7}"
        for method in methods:
            value = results[method].get((B, L), float("inf"))
            row += f"  {(f'{value:.1f}' if value < float('inf') else 'OOM'):>10}"
        for method in methods:
            if method == "fp16":
                continue
            reference = fp16_results.get((B, L), float("inf"))
            current = results[method].get((B, L), float("inf"))
            if reference < float("inf") and current < float("inf") and current > 0:
                row += f"  {reference/current:>10.2f}x"
            else:
                row += f"  {'N/A':>11}"
        print(row)
    print("═" * 110)
    records = [
        {
            "B": B,
            "L": L,
            "M": B * L,
            **{method: results[method][(B, L)] for method in methods},
        }
        for B, L in pairs
    ]
    print("__BENCH_JSON__:" + json.dumps({"prefill": records}))


if __name__ == "__main__":
    main()
