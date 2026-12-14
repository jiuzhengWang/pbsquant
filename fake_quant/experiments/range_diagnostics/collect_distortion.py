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

from compute_distortion import (  # noqa: E402
    compute_distortion,
    precompute_distortion_constants,
)
from data_loaders import load_calibration_windows  # noqa: E402


KEYS = ("D_QR", "D_PBR", "D_PBS", "E_QR", "E_PBR", "E_PBS")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="ckpts/ablation_full_block/models/Meta-Llama-3.1-8B",
    )
    parser.add_argument("--dataset", choices=["wikitext2", "c4"], required=True)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--chunk_size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    windows = load_calibration_windows(
        tokenizer, args.dataset, args.nsamples, args.seqlen, seed=args.seed
    )
    print(f"[data] {args.dataset}: {tuple(windows.shape)}", flush=True)

    model = LlamaForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    layers = model.model.layers
    num_layers = len(layers)
    print(f"[model] {args.model}; layers={num_layers}", flush=True)

    weight_checksum = layers[0].mlp.down_proj.weight.detach().float().sum().item()
    constants_per_layer = []
    for layer in layers:
        constants_per_layer.append(
            precompute_distortion_constants(
                layer.mlp.down_proj.weight, block_size=args.block_size
            )
        )
    print(
        f"[precompute] rotated FP32 weights for {num_layers} layers; "
        f"CUDA allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB",
        flush=True,
    )

    buffers = {key: [[] for _ in range(num_layers)] for key in KEYS}
    handles = []

    def make_hook(layer_idx):
        constants = constants_per_layer[layer_idx]

        def pre_hook(module, args_tuple):
            x = args_tuple[0]
            out = compute_distortion(x, constants, chunk_size=args.chunk_size)
            T = x.shape[1]
            for key in KEYS:
                buffers[key][layer_idx].append(out[key].view(-1, T)[0].cpu())
            return None

        return pre_hook

    for layer_idx, layer in enumerate(layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(layer_idx)))

    start = time.time()
    for i in range(args.nsamples):
        ids = windows[i : i + 1].to(device)
        model(ids)
        if (i + 1) % 4 == 0 or i == args.nsamples - 1:
            elapsed = time.time() - start
            print(
                f"[forward] {i + 1}/{args.nsamples}; "
                f"elapsed={elapsed:.1f}s; CUDA allocated={torch.cuda.memory_allocated(device) / 2**30:.2f} GiB",
                flush=True,
            )

    for handle in handles:
        handle.remove()
    assert weight_checksum == layers[0].mlp.down_proj.weight.detach().float().sum().item()

    arrays = {}
    for key in KEYS:
        arrays[key] = np.stack(
            [torch.stack(buffers[key][li], dim=0).numpy() for li in range(num_layers)],
            axis=0,
        ).astype(np.float32)

    meta = dict(
        model=args.model,
        dataset=args.dataset,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        block_size=args.block_size,
        chunk_size=args.chunk_size,
        seed=args.seed,
        weight_precision="fp16_unquantized",
        activation_quantization="symmetric_int4_absmax_round_clamp",
        accumulation="fp32",
    )
    np.savez(args.output, **arrays, meta=np.array(meta, dtype=object))
    print(f"[save] {args.output}; shape={arrays['D_QR'].shape}", flush=True)


if __name__ == "__main__":
    main()
