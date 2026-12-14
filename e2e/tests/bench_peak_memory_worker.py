"""Peak-memory measurement worker (single-process).

Measures three peaks for a given (model, method, batch) config:
  1. ``weights_gb``      — VRAM after loading the model
  2. ``prefill_peak_gb`` — peak during a single prefill forward
  3. ``decode_peak_gb``  — peak during the eager decode loop with StaticCache

Run as a *subprocess* from ``bench_peak_memory.py`` so OOM in one config
doesn't poison the parent's CUDA context.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from e2e.model_paths import E2E_MODELS


# Paths live in e2e/model_paths.py (env-overridable).
MODELS = {m["name"]: m for m in E2E_MODELS}


def _load_fp16(path):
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


def _load_quantized(ckpt_path):
    saved = json.loads((ckpt_path / "config.json").read_text())
    if saved.get("model_type") == "mistral_quarot":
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


@torch.inference_mode()
def measure(spec, method, B, prompt_len, n_decode):
    from transformers import StaticCache

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if method == "fp16":
        model = _load_fp16(spec["fp16_path"])
    else:
        model = _load_quantized(Path(spec["ckpt_dir"]) / "tbs")
    torch.cuda.synchronize()
    weights_peak = torch.cuda.max_memory_allocated()

    V = model.config.vocab_size
    device = next(model.parameters()).device

    prompt = torch.randint(0, V, (B, prompt_len), dtype=torch.long, device=device)
    cache = StaticCache(
        config=model.config,
        max_batch_size=B,
        max_cache_len=prompt_len + n_decode,
        device=device,
        dtype=torch.float16,
    )
    cache_pos = torch.arange(prompt_len, device=device)

    torch.cuda.reset_peak_memory_stats()
    out = model(prompt, past_key_values=cache, cache_position=cache_pos, use_cache=True)
    next_tok = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    prefill_peak = torch.cuda.max_memory_allocated()
    del out

    cache_pos1 = torch.empty(1, dtype=torch.long, device=device)
    torch.cuda.reset_peak_memory_stats()
    for step in range(n_decode):
        cache_pos1.fill_(prompt_len + step)
        o = model(
            next_tok,
            past_key_values=cache,
            cache_position=cache_pos1,
            use_cache=True,
        )
        next_tok = o.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    decode_peak = torch.cuda.max_memory_allocated()

    return {
        "status": "ok",
        "weights_gb": weights_peak / 2**30,
        "prefill_peak_gb": prefill_peak / 2**30,
        "decode_peak_gb": decode_peak / 2**30,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True, choices=list(MODELS.keys()))
    p.add_argument("--method", required=True, choices=["fp16", "tbs"])
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--prompt_len", type=int, default=2048)
    p.add_argument("--n_decode", type=int, default=128)
    args = p.parse_args()

    spec = MODELS[args.model_name]
    try:
        result = measure(spec, args.method, args.batch, args.prompt_len, args.n_decode)
    except torch.cuda.OutOfMemoryError as e:
        result = {"status": "oom", "msg": str(e)[:200]}
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            result = {"status": "oom", "msg": str(e)[:200]}
        else:
            raise

    print("__BENCH_JSON__:" + json.dumps(result))


if __name__ == "__main__":
    main()
