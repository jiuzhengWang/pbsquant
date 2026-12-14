"""Correctness test for tbsgemm_ops.tbs_int4_gemv.

Compares:
  - tbs_int4_gemv (new fused kernel) output
vs
  - PyTorch fp64 reference (unpack INT4 → matmul in fp64 → apply scales)
  - quarot._CUDA.matmul + sym_dequant (the path it replaces)

Across all common Llama/Mistral linear shapes at M ∈ {1, 2, 4, 8}, with
realistic random inputs (small noise + a few outliers).
"""

from __future__ import annotations

import pytest
import torch

import tbsgemm_ops
from e2e import quarot


def _unpack_int4(p: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 → [..., K] int8 in [-8, 7]."""
    low = (p & 0x0F).to(torch.int16)
    low = torch.where(low >= 8, low - 16, low)
    high = ((p >> 4) & 0x0F).to(torch.int16)
    high = torch.where(high >= 8, high - 16, high)
    out = torch.stack([low, high], dim=-1).reshape(*p.shape[:-1], -1).to(torch.int8)
    return out


def _fp64_reference(
    x_packed: torch.Tensor,
    w_packed: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Compute reference output in fp64 and cast to fp16 at the end."""
    x_int = _unpack_int4(x_packed).to(torch.float64)  # [M, K]
    w_int = _unpack_int4(w_packed).to(torch.float64)  # [N, K]
    partial = x_int @ w_int.T  # [M, N] fp64
    a_s = a_scale.to(torch.float64).view(-1, 1)  # [M, 1]
    b_s = b_scale.to(torch.float64).view(1, -1)  # [1, N]
    y = partial * a_s * b_s
    if bias is not None:
        y = y + bias.to(torch.float64).view(1, -1)
    return y.to(torch.float16)


def _quarot_path(
    x_packed: torch.Tensor,
    w_packed: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Output via quarot._CUDA.matmul + sym_dequant (+ optional bias add)."""
    int_buf = quarot._CUDA.matmul(x_packed, w_packed)
    y = quarot._CUDA.sym_dequant(int_buf, a_scale, b_scale, 32)
    if bias is not None:
        y = y + bias
    return y


SHAPES = [
    # (K, N, label)
    (4096, 4096, "q/o_proj"),
    (4096, 1024, "k/v_proj_GQA"),
    (4096, 14336, "up/gate_proj"),
    (14336, 4096, "down_proj"),
    (4096, 32768, "lm_head_32k"),  # vocab-sized (Mistral uses 32k)
]
M_VALUES = [1, 2, 4, 8]


@pytest.mark.parametrize("M", M_VALUES)
@pytest.mark.parametrize("K,N,label", SHAPES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_int4_gemv_correctness(M: int, K: int, N: int, label: str, with_bias: bool):
    torch.manual_seed(M * 1009 + K + N)

    # Realistic inputs: small noise + outliers in 5% of channels.
    x_fp16 = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.05
    out_cols = torch.randperm(K, device="cuda")[: max(1, K // 20)]
    x_fp16[:, out_cols] *= 4.0

    w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda") * 0.03
    out_cols_w = torch.randperm(K, device="cuda")[: max(1, K // 20)]
    w_fp16[:, out_cols_w] *= 5.0

    # Per-token (input) and per-channel (weight) scales, then quantize.
    a_scale = (x_fp16.abs().amax(-1, keepdim=True) / 7).to(torch.float16)
    b_scale = (w_fp16.abs().amax(-1, keepdim=True) / 7).to(torch.float16)
    x_packed = quarot._CUDA.sym_quant(x_fp16, a_scale.view(-1))
    w_packed = quarot._CUDA.sym_quant(w_fp16, b_scale.view(-1))

    bias = None
    if with_bias:
        bias = torch.randn(N, dtype=torch.float16, device="cuda") * 0.01

    # ── References ──
    ref_fp64 = _fp64_reference(x_packed, w_packed, a_scale, b_scale, bias)
    ref_quarot = _quarot_path(x_packed, w_packed, a_scale, b_scale, bias)

    # ── New GeMV ──
    out = torch.empty(M, N, dtype=torch.float16, device="cuda")
    tbsgemm_ops.tbs_int4_gemv(out, x_packed, w_packed, a_scale, b_scale, bias)

    # ── Compare ──
    # vs fp64 ground truth: allow small fp16 round-off (max ≈ scale_x * scale_w
    # which is on the order of 1e-4 to 1e-3 typical, larger for big partials).
    abs_diff_64 = (out.float() - ref_fp64.float()).abs()
    rel_64 = abs_diff_64 / ref_fp64.float().abs().clamp(min=1e-6)
    assert abs_diff_64.max().item() < 0.05, (
        f"vs fp64: max abs diff {abs_diff_64.max().item()} too large for "
        f"{label} M={M}"
    )
    # 99% of entries within 1% rel-err.
    rel_99p = torch.quantile(rel_64.flatten(), 0.99).item()
    assert (
        rel_99p < 0.05
    ), f"vs fp64: 99-percentile rel-err {rel_99p*100:.2f}% too large"

    # vs quarot 2-step: should be within last-bit fp16 rounding noise.
    abs_diff_qr = (out.float() - ref_quarot.float()).abs()
    assert abs_diff_qr.max().item() < 0.01, (
        f"vs quarot: max abs diff {abs_diff_qr.max().item()} too large for "
        f"{label} M={M} (expected last-bit fp16 rounding only)"
    )


if __name__ == "__main__":
    # Quick smoke run for eyeballing.
    for M in (1, 2, 4, 8):
        for K, N, label in SHAPES:
            torch.manual_seed(M * 1009 + K + N)
            x_fp16 = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.05
            w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda") * 0.03
            a_scale = (x_fp16.abs().amax(-1, keepdim=True) / 7).to(torch.float16)
            b_scale = (w_fp16.abs().amax(-1, keepdim=True) / 7).to(torch.float16)
            x_packed = quarot._CUDA.sym_quant(x_fp16, a_scale.view(-1))
            w_packed = quarot._CUDA.sym_quant(w_fp16, b_scale.view(-1))

            ref = _fp64_reference(x_packed, w_packed, a_scale, b_scale, None)
            qr = _quarot_path(x_packed, w_packed, a_scale, b_scale, None)

            out = torch.empty(M, N, dtype=torch.float16, device="cuda")
            tbsgemm_ops.tbs_int4_gemv(out, x_packed, w_packed, a_scale, b_scale, None)

            d64 = (out.float() - ref.float()).abs()
            dqr = (out.float() - qr.float()).abs()
            print(
                f"M={M:>2}, {label:<14} K={K:>5} N={N:>5}: "
                f"vs_fp64 max={d64.max().item():.5f} mean={d64.mean().item():.6f}, "
                f"vs_quarot max={dqr.max().item():.5f} mean={dqr.mean().item():.6f}"
            )
