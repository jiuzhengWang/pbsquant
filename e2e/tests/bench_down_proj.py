"""Microbench: ONE down_proj forward, FP16 vs QuaRot vs TBS-int.

Purpose: localize where the e2e speedup gap comes from. Select model shapes,
M values, and timing variants through the command-line options:

  fp16          : torch.nn.Linear(in, out)
  fp16-mat      : just the bare matmul (fp16 @ fp16.T)  — kernel-only floor
  quarot        : optimized QuaRot full down_proj (fused quantizer and small-M GeMV)
  quarot-ref    : reference QuaRot full down_proj (upstream Linear/Quantizer path)
  quarot-bare   : reference INT4 GEMM + dequant with pre-quantized inputs
  quarot-gemv-bare: optimized small-M INT4 GeMV with pre-quantized inputs
  tbs           : TbsIntDownProj (block-H + per-(token,block) quant + tbsgemm_w4a4_blockint)
  tbs-bare      : just the tbsgemm_w4a4_blockint kernel call (no Python prep)

Available shapes cover the down-projections used in the paper's kernel table.
"""

from __future__ import annotations

import torch
from contextlib import contextmanager

import tbsgemm_ops
from e2e import quarot
from e2e.tbs.nn import TbsIntDownProj


SHAPES = {
    "llama31_8b": (14336, 4096),
    "mistral_7b": (14336, 4096),
    "qwen3_8b": (12288, 4096),
    "qwen3_32b": (25600, 5120),
    "llama3_70b": (28672, 8192),
}
BLOCK = 128
RATIO_MAX = 1023
ALL_VARIANTS = (
    "fp16",
    "fp16_mat",
    "quarot",
    "quarot_ref",
    "quarot_bare",
    "quarot_gemv_bare",
    "tbs_ref",
    "tbs",
    "tbs_bare",
)


@contextmanager
def cuda_timed():
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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


def time_fn(fn, n_warmup=5, n_trials=20):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_trials):
        with cuda_timed() as t:
            fn()
        times.append(t["ms"])
    return median(times) * 1000  # → microseconds


def make_inputs(M, in_feat, out_feat):
    x = torch.randn(M, in_feat, dtype=torch.float16, device="cuda") * 0.05
    w_fp16 = torch.randn(out_feat, in_feat, dtype=torch.float16, device="cuda") * 0.03
    w_int4 = torch.randint(
        0, 256, (out_feat, in_feat // 2), dtype=torch.uint8, device="cuda"
    )
    w_scale_fp16 = torch.full((out_feat, 1), 0.001, dtype=torch.float16, device="cuda")
    w_scale_fp32 = w_scale_fp16.view(-1).float().contiguous()
    x_int4 = torch.randint(0, 256, (M, in_feat // 2), dtype=torch.uint8, device="cuda")
    s_per_token = torch.full((M, 1), 0.01, dtype=torch.float16, device="cuda")
    ratio = torch.full((M, in_feat // BLOCK), 512, dtype=torch.int16, device="cuda")
    a_global = torch.full((M,), 1e-5, dtype=torch.float32, device="cuda")
    return dict(
        x=x,
        w_fp16=w_fp16,
        w_int4=w_int4,
        w_scale_fp16=w_scale_fp16,
        w_scale_fp32=w_scale_fp32,
        x_int4=x_int4,
        s_per_token=s_per_token,
        ratio=ratio,
        a_global=a_global,
    )


def bench_one_M(
    M, in_feat, out_feat, n_warmup=5, n_trials=20, variants=ALL_VARIANTS
):
    inp = make_inputs(M, in_feat, out_feat)
    x, w_fp16, w_int4 = inp["x"], inp["w_fp16"], inp["w_int4"]
    results = {}

    if "fp16" in variants:
        lin_fp16 = torch.nn.Linear(
            in_feat, out_feat, bias=False, device="cuda", dtype=torch.float16
        )
        lin_fp16.weight.data.copy_(w_fp16)
        results["fp16"] = time_fn(
            lambda: lin_fp16(x), n_warmup=n_warmup, n_trials=n_trials
        )

    if "fp16_mat" in variants:
        out_buf = torch.empty(M, out_feat, dtype=torch.float16, device="cuda")

        def fp16_mat():
            torch.mm(x, w_fp16.t(), out=out_buf)

        results["fp16_mat"] = time_fn(
            fp16_mat, n_warmup=n_warmup, n_trials=n_trials
        )

    for name, fused in (("quarot", True), ("quarot_ref", False)):
        if name not in variants:
            continue
        lin4 = quarot.nn.Linear4bit(
            in_feat, out_feat, bias=False, dtype=torch.float16
        ).cuda()
        lin4.weight.copy_(w_int4)
        lin4.weight_scales.copy_(inp["w_scale_fp16"])
        quarot_seq = (
            torch.nn.Sequential(
                quarot.nn.OnlineHadamard(in_feat),
                quarot.nn.Quantizer(input_clip_ratio=1.0),
                lin4,
            )
            .cuda()
            .half()
        )
        for module in quarot_seq.modules():
            if hasattr(module, "had_rem_dim") and module.had_rem_dim is not None:
                module.had_rem_dim = module.had_rem_dim.half()
        quarot.nn.Linear4bit.use_fused_gemv = fused
        quarot.nn.Quantizer.use_fused = fused
        results[name] = time_fn(
            lambda: quarot_seq(x), n_warmup=n_warmup, n_trials=n_trials
        )

    if "quarot_bare" in variants:
        def quarot_bare():
            q = quarot._CUDA.matmul(inp["x_int4"], w_int4)
            return quarot._CUDA.sym_dequant(
                q, inp["s_per_token"], inp["w_scale_fp16"], 32
            )

        results["quarot_bare"] = time_fn(
            quarot_bare, n_warmup=n_warmup, n_trials=n_trials
        )

    if "quarot_gemv_bare" in variants:
        out_buf = torch.empty(M, out_feat, dtype=torch.float16, device="cuda")

        def quarot_gemv_bare():
            tbsgemm_ops.tbs_int4_gemv(
                out_buf,
                inp["x_int4"],
                w_int4,
                inp["s_per_token"].view(-1),
                inp["w_scale_fp16"],
                None,
            )

        results["quarot_gemv_bare"] = time_fn(
            quarot_gemv_bare, n_warmup=n_warmup, n_trials=n_trials
        )

    if "tbs_ref" in variants:
        tbs_layer_ref = TbsIntDownProj(in_feat, out_feat, bias=False).cuda()
        tbs_layer_ref.weight.copy_(w_int4)
        tbs_layer_ref.b_scales.copy_(inp["w_scale_fp32"])
        tbs_layer_ref.use_fused_quant = False
        results["tbs_ref"] = time_fn(
            lambda: tbs_layer_ref(x), n_warmup=n_warmup, n_trials=n_trials
        )

    if "tbs" in variants:
        tbs_layer = TbsIntDownProj(in_feat, out_feat, bias=False).cuda()
        tbs_layer.weight.copy_(w_int4)
        tbs_layer.b_scales.copy_(inp["w_scale_fp32"])
        results["tbs"] = time_fn(
            lambda: tbs_layer(x), n_warmup=n_warmup, n_trials=n_trials
        )

    if "tbs_bare" in variants:
        out_buf = torch.empty(M, out_feat, dtype=torch.float16, device="cuda")

        def tbs_bare():
            tbsgemm_ops.tbsgemm_w4a4_blockint(
                out_buf,
                inp["x_int4"],
                w_int4,
                inp["ratio"],
                inp["a_global"],
                inp["w_scale_fp32"],
                BLOCK,
                None,
            )

        results["tbs_bare"] = time_fn(
            tbs_bare, n_warmup=n_warmup, n_trials=n_trials
        )

    return results


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="llama31_8b")
    parser.add_argument("--ms", default="1,8,128,1024,2048")
    parser.add_argument("--variants", default=",".join(ALL_VARIANTS))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--n_trials", type=int, default=20)
    args = parser.parse_args()

    shape_names = list(SHAPES) if args.shapes == "all" else args.shapes.split(",")
    ms = [int(value) for value in args.ms.split(",")]
    variants = tuple(args.variants.split(","))
    unknown_shapes = set(shape_names) - set(SHAPES)
    unknown_variants = set(variants) - set(ALL_VARIANTS)
    assert not unknown_shapes, f"unknown shapes: {sorted(unknown_shapes)}"
    assert not unknown_variants, f"unknown variants: {sorted(unknown_variants)}"

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"warmup={args.warmup}, trials={args.n_trials}, variants={variants}")
    clock_warmup = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    for _ in range(1000):
        torch.mm(clock_warmup, clock_warmup)
    torch.cuda.synchronize()
    print(f"SM clock after warmup: {torch.cuda.clock_rate()} MHz")
    del clock_warmup
    torch.cuda.empty_cache()
    for shape_name in shape_names:
        in_feat, out_feat = SHAPES[shape_name]
        print(f"\nshape={shape_name}, K={in_feat}, N={out_feat}, block={BLOCK}")
        for M in ms:
            active_variants = variants
            if M not in (1, 2, 4, 8) and "quarot_gemv_bare" in active_variants:
                active_variants = tuple(
                    name for name in active_variants if name != "quarot_gemv_bare"
                )
            result = bench_one_M(
                M,
                in_feat,
                out_feat,
                n_warmup=args.warmup,
                n_trials=args.n_trials,
                variants=active_variants,
            )
            record = {
                "shape": shape_name,
                "K": in_feat,
                "N": out_feat,
                "M": M,
                "unit": "us",
                **result,
            }
            print("__BENCH_JSON__:" + json.dumps(record))
            values = "  ".join(
                f"{name}={result[name]:.1f}us" for name in active_variants
            )
            print(f"M={M:>5}: {values}", flush=True)


if __name__ == "__main__":
    main()
