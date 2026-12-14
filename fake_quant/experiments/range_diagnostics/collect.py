"""Collect per-token range factors from Llama-3.1-8B (or compatible) FP16.

Loads the model on a single CUDA device, registers a forward_pre_hook on
every `mlp.down_proj`, runs N calibration sequences of length T, and
dumps R_full / R_worst / R_avg to a single .npz with shape
[num_layers, N, T] each (fp32).

Hook fires once per forward; per-token math is fully vectorized via
`compute_range_factors`. Per-layer constants (u, full hadK) are
pre-computed and held on GPU between samples.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

_HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from compute_range_factors import (  # noqa: E402
    compute_range_factors,
    precompute_layer_constants,
)
from data_loaders import load_calibration_windows  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3.1-8B",
    )
    parser.add_argument("--dataset", choices=["wikitext2", "c4"], required=True)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    device = torch.device(args.device)

    # ---------------- tokenizer + data ----------------
    print(f"[load] tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(
        f"[load] dataset={args.dataset} nsamples={args.nsamples} seqlen={args.seqlen}"
    )
    windows = load_calibration_windows(
        tokenizer, args.dataset, args.nsamples, args.seqlen, seed=args.seed
    )
    print(f"[data] sampled windows: {tuple(windows.shape)}")

    # ---------------- model ---------------------------
    print(f"[load] model fp16 -> {device}")
    model = LlamaForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    print(
        f"[model] {num_layers} decoder layers; intermediate={model.config.intermediate_size}"
    )

    # Sanity: weights frozen
    weight_checksum = layers[0].mlp.down_proj.weight.detach().float().sum().item()

    # ---------------- precompute constants -----------
    print(f"[precompute] block_size={args.block_size}; building per-layer u, hadK_full")
    consts_per_layer = []
    for li, layer in enumerate(layers):
        consts = precompute_layer_constants(
            layer.mlp.down_proj.weight, block_size=args.block_size
        )
        # Move u to layer's device (model is sharded but here on one device).
        consts["u"] = consts["u"].to(device)
        consts_per_layer.append(consts)
    d = consts_per_layer[0]["d"]
    n_blocks = consts_per_layer[0]["n_blocks"]
    print(
        f"[precompute] d={d} n_blocks={n_blocks} K_full={consts_per_layer[0]['K_full']}"
    )

    # ---------------- hook installation --------------
    # Buffers: per-layer list of [T] tensors that we'll stack into [N, T] later.
    R_full_buf = [[] for _ in range(num_layers)]
    R_worst_buf = [[] for _ in range(num_layers)]
    R_avg_buf = [[] for _ in range(num_layers)]

    handles = []

    def make_hook(layer_idx):
        consts = consts_per_layer[layer_idx]

        def pre_hook(module, args_tuple):
            x = args_tuple[0]  # [B=1, T, d]
            out = compute_range_factors(x, consts, check_invariants=True)
            # Reshape to [B, T] then take first batch (we always run B=1).
            T_local = x.shape[1]
            R_full = out["R_full"].view(-1, T_local)[0].detach().cpu()
            R_worst = out["R_worst"].view(-1, T_local)[0].detach().cpu()
            R_avg = out["R_avg"].view(-1, T_local)[0].detach().cpu()
            R_full_buf[layer_idx].append(R_full)
            R_worst_buf[layer_idx].append(R_worst)
            R_avg_buf[layer_idx].append(R_avg)
            return None  # don't modify forward inputs

        return pre_hook

    for li, layer in enumerate(layers):
        h = layer.mlp.down_proj.register_forward_pre_hook(make_hook(li))
        handles.append(h)

    # ---------------- forward passes -----------------
    print(f"[forward] {args.nsamples} samples × {args.seqlen} tokens (B=1 each)")
    t0 = time.time()
    for i in range(args.nsamples):
        ids = windows[i : i + 1].to(device)
        model(ids)
        if (i + 1) % 8 == 0 or i == args.nsamples - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"[forward] {i + 1}/{args.nsamples}  ({rate:.2f} seq/s)")

    for h in handles:
        h.remove()

    # ---------------- pack + save --------------------
    R_full = np.stack(
        [torch.stack(R_full_buf[li], dim=0).numpy() for li in range(num_layers)],
        axis=0,
    )  # [L, N, T]
    R_worst = np.stack(
        [torch.stack(R_worst_buf[li], dim=0).numpy() for li in range(num_layers)],
        axis=0,
    )
    R_avg = np.stack(
        [torch.stack(R_avg_buf[li], dim=0).numpy() for li in range(num_layers)],
        axis=0,
    )
    print(f"[save] R_full shape {R_full.shape} dtype {R_full.dtype}")

    # Sanity: weights still unmodified
    weight_checksum_after = layers[0].mlp.down_proj.weight.detach().float().sum().item()
    assert (
        weight_checksum == weight_checksum_after
    ), "down_proj weight was mutated during collection"

    meta = dict(
        model=args.model,
        dataset=args.dataset,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        block_size=args.block_size,
        n_blocks=n_blocks,
        d=d,
        seed=args.seed,
    )
    np.savez(
        args.output,
        R_full=R_full.astype(np.float32),
        R_worst=R_worst.astype(np.float32),
        R_avg=R_avg.astype(np.float32),
        meta=np.array(meta, dtype=object),
    )
    print(f"[save] wrote {args.output}")

    # ---------------- summary -----------------------
    ratio_avg = R_avg / np.maximum(R_full, 1e-12)
    ratio_worst = R_worst / np.maximum(R_full, 1e-12)
    print("\n[summary] per-layer median ratios:")
    print("  layer | R_avg/R_full | R_worst/R_full")
    for li in range(num_layers):
        m_avg = np.median(ratio_avg[li])
        m_w = np.median(ratio_worst[li])
        print(f"  {li:5d} |    {m_avg:.3f}    |    {m_w:.3f}")
    print()
    print(f"[summary] overall median R_avg/R_full = {np.median(ratio_avg):.4f}")
    print(f"[summary] overall median R_worst/R_full = {np.median(ratio_worst):.4f}")


if __name__ == "__main__":
    main()
