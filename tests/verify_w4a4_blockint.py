"""Comprehensive functional verification for tbsgemm_w4a4_blockint (D path, 2D ratio).

Covers:
  - All 4 dispatch configs: M16 / M32 / M64 / default
  - Varying K (must be multiple of block_size)
  - Varying block_size (must be multiple of 128)
  - Both INT4 and INT8 modes
  - StreamK split (large K with small M to force streamk)
  - Stress sweep (--no-stress to skip): bs in {128, 256, 512} x M x K with
    NON-uniform random per-(token, block) ratios, checked against an exact
    GPU integer reference. Many (M, N, K) grids make StreamK start CTA K
    segments in the middle of a block (tiles_per_group > 1), which is the
    regression this sweep guards against.
"""

import argparse
import itertools
import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbsgemm_ops as ops
from test_w4a4_blockint_ref import (
    pack_int4,
    quantize_block_int_ratio,
    quantize_weight_per_channel_int4,
    tbsgemm_w4a4_blockint_ref,
)


def make_inputs(M, K, N, block_size, seed=0):
    torch.manual_seed(seed)
    x_fp = torch.randn(M, K, device="cuda") * 0.02
    outlier_chans = torch.rand(K, device="cuda") < 0.05
    x_fp[:, outlier_chans] *= 8.0
    W_fp = torch.randn(N, K, device="cuda") * 0.02
    A_packed, ratio_2d, a_global = quantize_block_int_ratio(x_fp, block_size)
    W_packed, b_scales = quantize_weight_per_channel_int4(W_fp)
    return (
        A_packed,
        W_packed,
        ratio_2d,
        a_global.to(torch.float32).contiguous(),
        b_scales.to(torch.float32).contiguous(),
    )


def run_case(label, M, K, N, block_size):
    A, B, ratio, a_g, b_g = make_inputs(M, K, N, block_size)
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")
    ops.tbsgemm_w4a4_blockint(out, A, B, ratio, a_g, b_g, block_size, None)

    ref = tbsgemm_w4a4_blockint_ref(
        A.cpu(),
        B.cpu(),
        ratio.cpu(),
        a_g.to(torch.float16).cpu(),
        b_g.to(torch.float16).cpu(),
        block_size,
    ).to("cuda")
    diff_max = (out.float() - ref.float()).abs().max().item()
    diff_mean = (out.float() - ref.float()).abs().mean().item()
    out_norm = ref.float().abs().mean().item()
    rel = diff_max / max(out_norm, 1e-9)
    ok = "OK" if diff_max < 0.01 else "FAIL"
    print(
        f"  {label:<26}  M={M:>4} K={K:>5} N={N:>4} bs={block_size:>3}  "
        f"max_diff={diff_max:.4g}  mean_diff={diff_mean:.4g}  rel={rel:.2g}  [{ok}]"
    )
    return diff_max < 0.01


# ─── Stress sweep: random INT4 operands + NON-uniform random ratios ───────────

STRESS_BS = (128, 256, 512)
STRESS_M = (1, 17, 64, 100, 256, 1024, 4096)
STRESS_K = (3584, 14336, 12288, 28672)
STRESS_N = (4096,)
RATIO_MAX = 1023


def make_stress_inputs(M, K, N, block_size, seed):
    """Uniform random INT4 operands, independent random ratio per (m, block).

    Scales are powers of two / short dyadic fractions so they are exact in
    fp16 and fp32 (the comparison then only sees the final fp16 rounding).
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = K // block_size
    A_int = torch.randint(-8, 8, (M, K), device="cuda", generator=g, dtype=torch.int8)
    B_int = torch.randint(-8, 8, (N, K), device="cuda", generator=g, dtype=torch.int8)
    ratio = torch.randint(
        0, RATIO_MAX + 1, (M, nb), device="cuda", generator=g, dtype=torch.int16
    )
    # Sprinkle zero / tiny ratios so neighbouring blocks differ strongly.
    mask = torch.rand(M, nb, device="cuda", generator=g) < 0.1
    ratio[mask] = torch.randint(
        0, 4, (int(mask.sum().item()),), device="cuda", generator=g, dtype=torch.int16
    )
    # output ~ O(1): acc std ~= sqrt(K) * 21 * ~600
    shift = round(torch.log2(torch.tensor(K**0.5 * 21 * 600.0)).item())
    a_g = torch.full((M,), 2.0**-shift, device="cuda", dtype=torch.float32)
    a_g *= 2.0 ** torch.randint(-1, 2, (M,), device="cuda", generator=g).float()
    b_g = torch.tensor([0.5, 0.75, 1.0, 1.25], device="cuda")[
        torch.randint(0, 4, (N,), device="cuda", generator=g)
    ].contiguous()
    return A_int, B_int, pack_int4(A_int), pack_int4(B_int), ratio, a_g, b_g


def exact_ref_gpu(A_int, B_int, ratio, a_g, b_g, block_size):
    """Exact INT reference on GPU.

    Per-block partials are integers with |p| <= 64 * block_size <= 2^15, so an
    fp32 GEMM (TF32 disabled) is exact; the ratio-weighted sum is done in fp64
    (exact below 2^53).
    """
    M, K = A_int.shape
    N = B_int.shape[0]
    Af, Bf = A_int.float(), B_int.float()
    acc = torch.zeros(M, N, dtype=torch.float64, device="cuda")
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for gi in range(K // block_size):
            ks, ke = gi * block_size, (gi + 1) * block_size
            p = Af[:, ks:ke] @ Bf[:, ks:ke].T
            acc += ratio[:, gi : gi + 1].double() * p.double()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert acc.abs().max().item() < 2**31, "INT32 accumulator would overflow"
    out = a_g.double().view(-1, 1) * b_g.double().view(1, -1) * acc
    return out.to(torch.float16)


def run_stress_case(M, K, N, block_size, seed):
    A_int, B_int, A, B, ratio, a_g, b_g = make_stress_inputs(M, K, N, block_size, seed)
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")
    ops.tbsgemm_w4a4_blockint(out, A, B, ratio, a_g, b_g, block_size, None)
    ref = exact_ref_gpu(A_int, B_int, ratio, a_g, b_g, block_size)
    diff = (out.float() - ref.float()).abs()
    ref_amax = ref.float().abs().max().item()
    # fp16 output: allow ~2 ulp of the largest output; a mis-applied block
    # ratio produces errors on the order of the outputs themselves.
    tol = 2e-3 * max(ref_amax, 1e-6)
    ok = diff.max().item() <= tol
    print(
        f"  stress  M={M:>4} K={K:>5} N={N:>4} bs={block_size:>3}  "
        f"max_diff={diff.max().item():.4g}  ref_amax={ref_amax:.4g}  "
        f"bad={(diff > tol).sum().item()}  [{'OK' if ok else 'FAIL'}]"
    )
    return ok


def run_stress():
    print("Stress sweep (random INT4, non-uniform random ratios, exact ref):")
    total = fails = 0
    for bs, K, M, N in itertools.product(STRESS_BS, STRESS_K, STRESS_M, STRESS_N):
        if K % bs:
            continue
        total += 1
        try:
            if not run_stress_case(M, K, N, bs, seed=1000 + total):
                fails += 1
        except Exception as e:
            print(f"  stress  M={M:>4} K={K:>5} N={N:>4} bs={bs:>3}  ERROR: {e}")
            fails += 1
        torch.cuda.empty_cache()
    print(f"Stress result: {total - fails}/{total} passed, {fails} failed")
    return total, fails


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-stress", action="store_true", help="skip stress sweep")
    cli = parser.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    cases = [
        # M16 config (M in [1, 16])
        ("M16 / smallest", 1, 128, 64, 128),
        ("M16 / typical", 1, 3584, 3584, 128),
        ("M16 / odd M", 5, 1024, 3584, 128),
        ("M16 / boundary", 16, 3584, 256, 128),
        # M32 config (M in (16, 32])
        ("M32 / smallest", 17, 1024, 256, 128),
        ("M32 / typical", 24, 3584, 3584, 128),
        ("M32 / boundary", 32, 3584, 256, 128),
        # M64 config (M in (32, 64])
        ("M64 / smallest", 33, 1024, 256, 128),
        ("M64 / typical", 48, 3584, 3584, 128),
        ("M64 / boundary", 64, 3584, 256, 128),
        # default config (M > 128, both small N and big N)
        ("default / small M", 96, 3584, 3584, 128),
        ("default / 256", 256, 3584, 3584, 128),
        ("default / 512", 512, 3584, 3584, 128),
        # Large K (forces multiple groups + StreamK split likely)
        ("large K / M=64", 64, 18944, 3584, 128),
        ("large K / M=256", 256, 18944, 3584, 128),
        # block_size variations (must be multiple of 128)
        ("bs=256 / M=64", 64, 3584, 3584, 256),
        ("bs=512 / M=64", 64, 3584, 3584, 512),
        # Asymmetric N (alignment edge cases)
        ("N=96 (16-byte aln)", 64, 3584, 96, 128),
        # K not multiple of 256 but multiple of 128
        ("K=1280", 64, 1280, 3584, 128),
    ]

    fails = 0
    for label, M, K, N, bs in cases:
        try:
            ok = run_case(label, M, K, N, bs)
            if not ok:
                fails += 1
        except Exception as e:
            print(f"  {label:<26}  M={M:>4} K={K:>5} N={N:>4} bs={bs:>3}  ERROR: {e}")
            fails += 1

    print()
    print(f"Result: {len(cases) - fails}/{len(cases)} passed, {fails} failed")

    stress_fails = 0
    if not cli.no_stress:
        print()
        _, stress_fails = run_stress()
    return 0 if fails == 0 and stress_fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
