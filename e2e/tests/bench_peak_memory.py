"""Peak memory bench driver — spawns one subprocess per (model, method, batch)
to isolate OOM.

Output table: weights / prefill peak / decode peak / fp16/tbs ratio.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


MODELS = ["Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"]
METHODS = ["fp16", "tbs"]
BATCHES = [1, 4, 8, 16, 32]


def run_worker(model_name, method, batch, prompt_len, n_decode, gpu="5"):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [
        sys.executable,
        "-m",
        "e2e.tests.bench_peak_memory_worker",
        "--model_name",
        model_name,
        "--method",
        method,
        "--batch",
        str(batch),
        "--prompt_len",
        str(prompt_len),
        "--n_decode",
        str(n_decode),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    # Parse the JSON marker.
    out = proc.stdout + proc.stderr
    for line in out.splitlines():
        if line.startswith("__BENCH_JSON__:"):
            return json.loads(line[len("__BENCH_JSON__:") :])
    # Worker died without printing JSON.
    return {
        "status": "crash",
        "msg": (proc.stderr or proc.stdout)[-500:],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt_len", type=int, default=2048)
    p.add_argument("--n_decode", type=int, default=128)
    p.add_argument("--gpu", default="5")
    p.add_argument("--batches", default=",".join(str(b) for b in BATCHES))
    p.add_argument("--models", default=",".join(MODELS))
    args = p.parse_args()

    batches = [int(b) for b in args.batches.split(",")]
    models = [m.strip() for m in args.models.split(",")]

    print(f"GPU: CUDA_VISIBLE_DEVICES={args.gpu}")
    print(f"prompt_len={args.prompt_len}, n_decode={args.n_decode}")

    results: dict[str, dict[str, dict[int, dict]]] = {}
    for model in models:
        results[model] = {"fp16": {}, "tbs": {}}
        for method in METHODS:
            print(f"\n━━━ {model} · {method} ━━━")
            for B in batches:
                r = run_worker(
                    model, method, B, args.prompt_len, args.n_decode, gpu=args.gpu
                )
                results[model][method][B] = r
                if r.get("status") == "ok":
                    print(
                        f"  B={B:>3}: weights={r['weights_gb']:.2f}GB  "
                        f"prefill={r['prefill_peak_gb']:.2f}GB  "
                        f"decode={r['decode_peak_gb']:.2f}GB"
                    )
                else:
                    print(f"  B={B:>3}: {r.get('status', '?')}")

    # ── Summary tables ──
    print(f"\n{'═' * 90}")
    print("PEAK MEMORY (GB) · weights / prefill / decode")
    print("═" * 90)
    for model in models:
        print(f"\n• {model}")
        print(
            f"  {'B':>3}  "
            f"{'fp16 weights':>12}  {'fp16 prefill':>12}  {'fp16 decode':>12}  "
            f"{'tbs weights':>12}  {'tbs prefill':>12}  {'tbs decode':>12}  "
            f"{'decode savings':>15}"
        )
        for B in batches:
            f = results[model]["fp16"].get(B, {})
            t = results[model]["tbs"].get(B, {})

            def cell(d, key):
                if d.get("status") == "ok":
                    return f"{d[key]:.2f} GB"
                return d.get("status", "?")

            sp_decode = "N/A"
            if f.get("status") == "ok" and t.get("status") == "ok":
                sp_decode = f"{f['decode_peak_gb'] / t['decode_peak_gb']:.2f}x"

            print(
                f"  {B:>3}  "
                f"{cell(f, 'weights_gb'):>12}  "
                f"{cell(f, 'prefill_peak_gb'):>12}  "
                f"{cell(f, 'decode_peak_gb'):>12}  "
                f"{cell(t, 'weights_gb'):>12}  "
                f"{cell(t, 'prefill_peak_gb'):>12}  "
                f"{cell(t, 'decode_peak_gb'):>12}  "
                f"{sp_decode:>15}"
            )
    print()


if __name__ == "__main__":
    main()
