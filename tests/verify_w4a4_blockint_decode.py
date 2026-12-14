"""Verification + benchmark for the new W4A4 decode kernel.

  - Compares output of `tbsgemv_w4a4_blockint` against the python reference
    (`tbsgemm_w4a4_blockint_ref`) for various M, K, N, block_size.
  - Compares latency against the existing CUTLASS path (`tbsgemm_w4a4_blockint`)
    and FP16 baseline.
"""

import argparse
import functools
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbsgemm_ops as ops  # noqa: E402
from test_w4a4_blockint_ref import (  # noqa: E402
    quantize_block_int_ratio,
    quantize_weight_per_channel_int4,
    tbsgemm_w4a4_blockint_ref,
)


def cuda_benchmark(warmup=30, iters=100):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            kernel_fn = fn(*args, **kwargs)
            for _ in range(warmup):
                kernel_fn()
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                kernel_fn()
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end) * 1000)  # ms -> us
            times.sort()
            return times[len(times) // 2]

        return wrapper

    return decorator


def make_inputs(M, K, N, block_size, seed=0):
    torch.manual_seed(seed)
    x_fp = torch.randn(M, K, device="cuda") * 0.02
    outlier = torch.rand(K, device="cuda") < 0.05
    x_fp[:, outlier] *= 8.0
    W_fp = torch.randn(N, K, device="cuda") * 0.02
    A_packed, ratio_2d, a_global = quantize_block_int_ratio(x_fp, block_size)
    W_packed, b_scales = quantize_weight_per_channel_int4(W_fp)
    return {
        "A": A_packed,
        "B": W_packed,
        "ratio": ratio_2d,
        "a_scale": a_global.to(torch.float32).contiguous(),
        "b_scale": b_scales.to(torch.float32).contiguous(),
    }


def run_correctness(label, M, K, N, block_size):
    d = make_inputs(M, K, N, block_size)
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")
    ops.tbsgemv_w4a4_blockint(
        out, d["A"], d["B"], d["ratio"], d["a_scale"], d["b_scale"], block_size, None
    )

    ref = tbsgemm_w4a4_blockint_ref(
        d["A"].cpu(),
        d["B"].cpu(),
        d["ratio"].cpu(),
        d["a_scale"].to(torch.float16).cpu(),
        d["b_scale"].to(torch.float16).cpu(),
        block_size,
    ).to("cuda")
    diff_max = (out.float() - ref.float()).abs().max().item()
    diff_mean = (out.float() - ref.float()).abs().mean().item()
    norm = ref.float().abs().mean().item()
    rel = diff_max / max(norm, 1e-9)
    ok = "OK" if diff_max < 0.01 else "FAIL"
    print(
        f"  {label:<28} M={M:>2} K={K:>5} N={N:>4} bs={block_size:>3}  "
        f"max={diff_max:.4g} mean={diff_mean:.4g} rel={rel:.2g}  [{ok}]"
    )
    return diff_max < 0.01


def correctness_suite():
    print("--- correctness ---")
    cases = [
        ("M=1 / smallest", 1, 128, 64, 128),
        ("M=1 / typical", 1, 18944, 3584, 128),
        ("M=1 / odd N", 1, 3584, 256, 128),
        ("M=2 / typical", 2, 18944, 3584, 128),
        ("M=4 / typical", 4, 18944, 3584, 128),
        ("M=4 / small K", 4, 256, 256, 128),
        ("M=8 / typical", 8, 18944, 3584, 128),
        ("M=8 / boundary", 8, 1024, 3584, 128),
        ("M=3 / typical", 3, 18944, 3584, 128),
        ("M=5 / typical", 5, 18944, 3584, 128),
        ("M=7 / typical", 7, 18944, 3584, 128),
        ("bs=256 / M=4", 4, 3584, 3584, 256),
        ("bs=512 / M=4", 4, 3584, 3584, 512),
        ("K=1280 / M=4", 4, 1280, 3584, 128),
    ]
    fails = 0
    for c in cases:
        try:
            ok = run_correctness(*c)
            if not ok:
                fails += 1
        except Exception as e:
            print(f"  {c[0]:<28} ERROR: {e}")
            fails += 1
    print(f"  -> {len(cases)-fails}/{len(cases)} passed")
    return fails


@cuda_benchmark()
def bench_decode(M, K, N, bs):
    d = make_inputs(M, K, N, bs)
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")

    def kernel():
        ops.tbsgemv_w4a4_blockint(
            out, d["A"], d["B"], d["ratio"], d["a_scale"], d["b_scale"], bs, None
        )

    return kernel


@cuda_benchmark()
def bench_cutlass(M, K, N, bs):
    d = make_inputs(M, K, N, bs)
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")

    def kernel():
        ops.tbsgemm_w4a4_blockint(
            out, d["A"], d["B"], d["ratio"], d["a_scale"], d["b_scale"], bs, None
        )

    return kernel


@cuda_benchmark()
def bench_fp16(M, K, N):
    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(N, K, dtype=torch.float16, device="cuda")
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")

    def kernel():
        torch.mm(A, B.T, out=out)

    return kernel


def perf_suite(K, N, bs):
    print(f"\n--- perf  K={K} N={N} bs={bs} ---")
    print(
        f"{'M':>3} | {'fp16':>10} | {'CUTLASS':>10} | {'decode':>10} | "
        f"{'speedup_dec/cut':>15} | {'speedup_dec/fp16':>16}"
    )
    print("-" * 90)
    for M in [1, 2, 3, 4, 5, 6, 7, 8]:
        t_fp = bench_fp16(M, K, N)
        t_ct = bench_cutlass(M, K, N, bs)
        t_dec = bench_decode(M, K, N, bs)
        print(
            f"{M:>3} | {t_fp:>8.1f}us | {t_ct:>8.1f}us | {t_dec:>8.1f}us | "
            f"{t_ct/t_dec:>14.2f}x | {t_fp/t_dec:>15.2f}x"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=18944)
    parser.add_argument("--n", type=int, default=3584)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--no-correctness", action="store_true")
    parser.add_argument("--no-perf", action="store_true")
    args = parser.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    fails = 0
    if not args.no_correctness:
        fails = correctness_suite()
    if not args.no_perf:
        perf_suite(args.k, args.n, args.bs)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
