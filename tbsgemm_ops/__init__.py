"""Public APIs for the PBS INT4 and QuaRot CUDA extensions."""

import torch  # noqa: F401

from . import _tbsgemm_w4a4_blockint
from . import _tbs_int_quant
from . import _tbs_int4_gemv


def tbsgemm_w4a4_blockint(
    out, a, b, int_ratios, a_scales, b_scales, block_size, bias=None
):
    """
    Fused INT4/INT8 GEMM with per-K-group INT16 ratio (integer mainloop).

    Per-(token, block) INT16 ratios scale INT32 partial products before the
    floating-point epilogue. The K-loop accumulation is INT32 + IMAD, with NO
    fp32 ops in the mainloop. Caller must ensure (worst-case partial) * (max
    ratio) * num_groups fits into INT32 (RATIO_MAX <= 1023 is safe for K<=18944).

    Dispatch strategy (benchmarked on A100/H100):
        - M <= 8  → decode kernel (mv, dp4a CUDA-core, fastest for tiny M)
        - M >  8  → CUTLASS tensor-core GEMM (mm)

    Args:
        out: [M, N] FLOAT16/BF16, pre-allocated output (in-place)
        a: [M, K] INT8  or  [M, K//2] UINT8 (INT4 packed, 2 per byte)
        b: [N, K] INT8  or  [N, K//2] UINT8 (INT4 packed, 2 per byte)
        int_ratios: [M, K/block_size] INT16 (2D per-token/block only)
        a_scales: [M] or [1] FLOAT32, per-token amplifier-corrected scale
        b_scales: [N] or [1] FLOAT32, per-channel weight scale
        block_size: int, group size along K in elements (multiple of 128)
        bias: [N] FLOAT16/BF16 or None
    """
    M = a.size(0)
    if (
        M <= 8
        and a.dtype == torch.uint8
        and b.dtype == torch.uint8
        and out.dtype == torch.float16
        and int_ratios.dim() == 2
    ):
        return _tbsgemm_w4a4_blockint.mv(
            out, a, b, int_ratios, block_size, a_scales, b_scales, bias
        )
    return _tbsgemm_w4a4_blockint.mm(
        out, a, b, int_ratios, block_size, a_scales, b_scales, bias
    )


def tbsgemv_w4a4_blockint(
    out, a, b, int_ratios, a_scales, b_scales, block_size, bias=None
):
    """
    Decode (GeMV) kernel for W4A4 with per-(token, block) INT16 ratio.

    Drop-in replacement for tbsgemm_w4a4_blockint when M <= 4 (autoregressive
    decode). Uses CUDA-core __dp4a + per-CTA shmem ratio cache, no CUTLASS
    overhead for very small M.

    Constraints (decode-specialised):
        - INT4 only (a/b dtype = uint8 packed)
        - 2D int_ratios [M, K/block_size] required (per-(token, block))
        - Output dtype must be float16
        - 1 <= M <= 4

    Args:
        out: [M, N] FLOAT16, pre-allocated output (in-place)
        a: [M, K//2] UINT8 (INT4 packed)
        b: [N, K//2] UINT8 (INT4 packed)
        int_ratios: [M, K/block_size] INT16
        a_scales: [M] or [1] FLOAT32
        b_scales: [N] or [1] FLOAT32
        block_size: int (multiple of 32)
        bias: [N] FLOAT16 or None
    """
    return _tbsgemm_w4a4_blockint.mv(
        out, a, b, int_ratios, block_size, a_scales, b_scales, bias
    )


def tbs_int4_gemv(out, a, b, a_scale, b_scale, bias=None):
    """INT4 GeMV with per-token + per-channel fp16 scales (M ≤ 8).

    Drop-in replacement for the QuaRot ``Linear4bit.forward`` two-step
    path (``quarot._CUDA.matmul`` → ``quarot._CUDA.sym_dequant``):

        out[m, n] = a_scale[m] * b_scale[n] * Σ_k A_int[m,k] * B_int[n,k]
                    + bias[n]

    Optimized for the q/k/v/o/up/gate shapes (K=4096, varying N).
    Uses dp4a + LDG.128 + warp shuffle reduce, fused fp32 epilogue → fp16.

    Args:
        out:     [M, N] FLOAT16, pre-allocated, contiguous (in-place).
        a:       [M, K/2] UINT8, INT4 packed (low nibble = even index).
        b:       [N, K/2] UINT8, INT4 packed.
        a_scale: [M] or [M, 1] FLOAT16, per-token absmax/7.
        b_scale: [N] or [N, 1] FLOAT16, per-channel weight scale.
        bias:    [N] FLOAT16 or None.

    Constraints:
        - M ∈ {1, 2, 4, 8}
        - K must be a multiple of 32
        - N must be a multiple of CtaN ∈ {16, 8, 4} (kernel picks the largest
          CtaN that divides N; falls back gracefully).
    """
    return _tbs_int4_gemv.gemv(out, a, b, a_scale.view(-1), b_scale.view(-1), bias)


def tbs_int_quant_pack(x, ratio_max=1023):
    """Fused block-128 Hadamard + per-(token, block) INT4 quantization + pack.

    Replaces the PyTorch op chain in TbsIntDownProj.forward (block H then
    absmax then ratio then quantize then pack) with a single CUDA kernel.

    Args:
        x: [M, K] FLOAT16, contiguous, K must be a multiple of 128.
        ratio_max: int (default 1023, 10-bit). Caller must ensure
            (worst-case partial) * (max ratio) * num_blocks fits INT32.

    Returns:
        (x_packed, ratio, a_global) where:
            x_packed:  [M, K // 2]  UINT8 — INT4 packed (low nibble = even k)
            ratio:     [M, K / 128] INT16, in [0, ratio_max]
            a_global:  [M]           FLOAT32 — token_max / 7 / ratio_max

    block_size is hardcoded to 128 (matches the kernel and TbsIntDownProj).
    """
    assert x.dim() == 2, f"x must be 2D, got shape {tuple(x.shape)}"
    assert x.dtype == torch.float16, f"x dtype must be float16, got {x.dtype}"
    M, K = x.shape
    assert K % 128 == 0, f"K ({K}) must be a multiple of 128"
    num_blocks = K // 128

    x = x.contiguous()
    x_packed = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    ratio = torch.empty(M, num_blocks, dtype=torch.int16, device=x.device)
    a_global = torch.empty(M, dtype=torch.float32, device=x.device)
    _tbs_int_quant.quant_pack(x, x_packed, ratio, a_global, ratio_max)
    return x_packed, ratio, a_global


__all__ = [
    "tbsgemm_w4a4_blockint",
    "tbsgemv_w4a4_blockint",
    "tbs_int_quant_pack",
    "tbs_int4_gemv",
]
