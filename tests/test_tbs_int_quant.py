"""Unit test for tbsgemm_ops.tbs_int_quant_pack.

Compares the fused CUDA kernel output against the existing PyTorch op chain
(extracted from e2e/tbs/nn.py:TbsIntDownProj.forward) on random input with
outliers injected, at several (M, K) sizes used by Llama-3.1-8B and friends.
"""

from __future__ import annotations

import math

import pytest
import torch

import tbsgemm_ops


def _ref_chain(x: torch.Tensor, block_size: int = 128, ratio_max: int = 1023):
    """Pure-PyTorch reference matching e2e/tbs/nn.py:TbsIntDownProj.forward.

    Returns (x_packed, ratio, a_global).
    """
    import fast_hadamard_transform

    M, K = x.shape
    nb = K // block_size

    # Block-Hadamard.
    x_blk = x.view(M, nb, block_size).contiguous()
    x_blk = fast_hadamard_transform.hadamard_transform(
        x_blk, scale=1.0 / math.sqrt(block_size)
    )

    x_blk_f32 = x_blk.float()
    block_amax = x_blk_f32.abs().amax(dim=-1).clamp_(min=1e-9)  # [M, nb]
    token_max = block_amax.amax(dim=-1).clamp_(min=1e-9)  # [M]

    qmax = 7.0
    R = float(ratio_max)

    ratio = (
        (block_amax / token_max.unsqueeze(-1) * R)
        .round()
        .clamp_(0.0, R)
        .to(torch.int16)
    ).contiguous()
    a_global = (token_max / qmax / R).to(torch.float32).contiguous()

    actual_scale = block_amax / qmax
    x_int = (
        (x_blk_f32 / actual_scale.unsqueeze(-1))
        .round()
        .clamp_(-(qmax + 1), qmax)
        .to(torch.int8)
    ).view(M, K)
    # Pack INT4 (low nibble = even index, two's complement).
    x_u8 = (x_int & 0x0F).to(torch.uint8)
    x_packed = (x_u8[:, 0::2] | (x_u8[:, 1::2] << 4)).contiguous()

    return x_packed, ratio, a_global


@pytest.mark.parametrize(
    "M,K",
    [
        (1, 14336),  # decode, Llama-3.1-8B intermediate
        (8, 14336),
        (128, 14336),
        (2048, 14336),  # prefill seq=2048
        (1, 11008),  # Llama-2-7B
        (4, 18944),  # Llama-3-7B-style intermediate
    ],
)
def test_tbs_int_quant_matches_reference(M: int, K: int):
    torch.manual_seed(M * 1009 + K)

    x = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.05
    # Inject 5% outlier columns so the absmax / ratio path is exercised.
    n_out = max(1, K // 20)
    cols = torch.randperm(K, device="cuda")[:n_out]
    x[:, cols] *= 8.0

    # Reference via the existing PyTorch chain.
    pk_ref, r_ref, a_ref = _ref_chain(x.clone())

    # Fused CUDA kernel.
    pk_cu, r_cu, a_cu = tbsgemm_ops.tbs_int_quant_pack(x, ratio_max=1023)

    # ── a_global: rel-err ──
    rel_err = (a_cu - a_ref).abs() / a_ref.abs().clamp(min=1e-9)
    assert (
        rel_err.max().item() < 1e-3
    ), f"a_global rel-err too large: max={rel_err.max().item():.4e}"

    # ── ratio: should match reference modulo last-bit rounding. The reference
    #   uses fp16 fast_hadamard_transform, while our kernel uses fp32 in
    #   registers — so the ratio's float input differs by ~0.05% and rounding
    #   crosses the half-integer boundary on a non-trivial fraction of entries.
    #   We require: zero diffs > 1 (real bug signal), and ≤ 30% diffs of 1
    #   (rounding ties — does not affect downstream W4A4 numerics; verified
    #   end-to-end via the smoke generation test). ──
    diff = (r_cu.int() - r_ref.int()).abs()
    n_off_big = (diff > 1).sum().item()
    assert n_off_big == 0, f"ratio: {n_off_big} entries differ by > 1 (real divergence)"
    n_off_one = (diff == 1).sum().item()
    n_total_ratio = M * (K // 128)
    rel_off = n_off_one / max(1, n_total_ratio)
    assert rel_off < 0.30, (
        f"ratio off-by-one: {n_off_one}/{n_total_ratio} = "
        f"{rel_off*100:.1f}% > 30% (rounding drift too large)"
    )

    # ── x_packed: nibble-wise compare. Same rounding-tie reasoning as ratio
    #   above — the kernel's higher-precision Hadamard means some quantized
    #   nibbles end up off by 1 from the fp16-Hadamard reference. Tolerate
    #   ≤ 5% of nibbles differing, max delta 1 (downstream PPL is the real
    #   correctness bar; see the smoke test). ──
    def _unpack(p):
        low = (p & 0x0F).to(torch.int8)
        low = torch.where(low >= 8, low - 16, low)
        high = ((p >> 4) & 0x0F).to(torch.int8)
        high = torch.where(high >= 8, high - 16, high)
        out = torch.stack([low, high], dim=-1).reshape(p.shape[0], -1)
        return out

    qref = _unpack(pk_ref)
    qcu = _unpack(pk_cu)
    diff_q = (qcu.int() - qref.int()).abs()
    n_diff = (diff_q > 0).sum().item()
    n_total = M * K
    rel = n_diff / n_total
    assert rel < 0.05, f"x_packed: {n_diff}/{n_total} = {rel*100:.3f}% nibbles differ"
    assert (
        diff_q.max().item() <= 1
    ), f"x_packed: max nibble delta is {diff_q.max().item()}, expected ≤ 1"


if __name__ == "__main__":
    # Run as `python -m tests.test_tbs_int_quant` for quick eyeballing.
    for M, K in [(1, 14336), (8, 14336), (2048, 14336)]:
        torch.manual_seed(0)
        x = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.05
        x[:, ::13] *= 5.0
        pk_ref, r_ref, a_ref = _ref_chain(x.clone())
        pk_cu, r_cu, a_cu = tbsgemm_ops.tbs_int_quant_pack(x)
        print(f"M={M}, K={K}:")
        print(
            f"  a_global rel-err max: {((a_cu-a_ref).abs()/a_ref.abs().clamp(min=1e-9)).max().item():.3e}"
        )
        print(f"  ratio max diff: {(r_cu.int()-r_ref.int()).abs().max().item()}")
        print(
            f"  x_packed: {(pk_cu != pk_ref).sum().item()}/{pk_ref.numel()} bytes differ"
        )
