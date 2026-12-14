"""PyTorch reference for tbsgemm_w4a4_blockint.

API design:
    out[M, N] fp16  = bias[N] + (b_scales[N] * a_global[M]) * Σ_g  ratio[m,g] * partial[m,n,g]
                      partial[m,n,g] = Σ_{k in K-block g}  A_int4[m,k] * B_int4[n,k]

Inputs:
    A: [M, K/2]    uint8 (packed INT4, low nibble = even index, high = odd)
    B: [N, K/2]    uint8 (same packing)
    block_int_ratio: [M, K/block_size] int16 (in [0, RATIO_MAX], typ. [0, 1023])
    a_global: [M] fp16 (per-token amplifier: token_max_abs / qmax / RATIO_MAX)
    b_scales: [N] fp16 (per-channel weight scale)
    block_size: int (must be multiple of 128, K-axis group size)
    bias: [N] fp16 or None
"""

from __future__ import annotations
import torch


def unpack_int4(packed_uint8: torch.Tensor) -> torch.Tensor:
    """[..., K/2] uint8 → [..., K] int8 with values in [-8, 7]."""
    low = packed_uint8 & 0x0F
    high = (packed_uint8 >> 4) & 0x0F
    # sign-extend: nibbles >=8 are negative
    low = torch.where(low >= 8, low.to(torch.int16) - 16, low.to(torch.int16)).to(
        torch.int8
    )
    high = torch.where(high >= 8, high.to(torch.int16) - 16, high.to(torch.int16)).to(
        torch.int8
    )
    out = torch.stack([low, high], dim=-1).reshape(*packed_uint8.shape[:-1], -1)
    return out


def pack_int4(int8_tensor: torch.Tensor) -> torch.Tensor:
    """[..., K] int8 (in [-8, 7]) → [..., K/2] uint8."""
    assert int8_tensor.shape[-1] % 2 == 0
    low = int8_tensor[..., 0::2].to(torch.uint8) & 0x0F
    high = (int8_tensor[..., 1::2].to(torch.uint8) & 0x0F) << 4
    return low | high


def tbsgemm_w4a4_blockint_ref(
    A_packed: torch.Tensor,  # [M, K/2] uint8
    B_packed: torch.Tensor,  # [N, K/2] uint8
    block_int_ratio: torch.Tensor,  # [M, K/block_size] int16 or int32
    a_global: torch.Tensor,  # [M] fp16
    b_scales: torch.Tensor,  # [N] fp16
    block_size: int,
    bias: torch.Tensor | None = None,  # [N] fp16
) -> torch.Tensor:  # [M, N] fp16
    M = A_packed.shape[0]
    N = B_packed.shape[0]
    K = A_packed.shape[1] * 2
    assert B_packed.shape[1] * 2 == K
    assert K % block_size == 0
    num_blocks = K // block_size

    A_int = unpack_int4(A_packed).to(torch.int32)  # [M, K]
    B_int = unpack_int4(B_packed).to(torch.int32)  # [N, K]

    # Simulate INT32 mainloop accumulation in int64 (to detect overflow only)
    acc = torch.zeros(M, N, dtype=torch.int64, device=A_packed.device)
    for g in range(num_blocks):
        ks, ke = g * block_size, (g + 1) * block_size
        partial = (
            A_int[:, ks:ke] @ B_int[:, ks:ke].T
        )  # [M, N] int32 (held as int64 here)
        # IMAD: acc += ratio[:, g] * partial (2D ratio only)
        ratio_g = block_int_ratio[:, g].to(torch.int64).unsqueeze(-1)  # [M, 1]
        acc += ratio_g * partial.to(torch.int64)

    # Sanity: real kernel uses INT32; report if simulator overflowed it
    int32_max = (1 << 31) - 1
    int32_min = -(1 << 31)
    if (acc > int32_max).any() or (acc < int32_min).any():
        print("[ref] WARNING: INT32 accumulator would overflow at this config")

    # Epilogue: a_global * b_scales * acc (broadcast), + bias
    out = (
        a_global.to(torch.float32).view(-1, 1)
        * b_scales.to(torch.float32).view(1, -1)
        * acc.to(torch.float32)
    )
    if bias is not None:
        out = out + bias.to(torch.float32).view(1, -1)
    return out.to(torch.float16)


# ─── Quantization helpers (typical fake_quant flow) ──────────────────────────


def quantize_block_int_ratio(
    x: torch.Tensor,  # [M, K] fp16/fp32
    block_size: int,
    qmax: int = 7,  # INT4 sym (range [-8, 7])
    ratio_max: int = 1023,  # 10-bit, INT32-acc-safe
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (A_packed_uint8, block_int_ratio_int16, a_global_fp16)."""
    M, K = x.shape
    assert K % block_size == 0
    num_blocks = K // block_size
    x_blocks = x.float().reshape(M, num_blocks, block_size)

    block_amax = x_blocks.abs().amax(dim=-1).clamp_(min=1e-9)  # [M, num_blocks]
    token_max = block_amax.amax(dim=-1).clamp_(min=1e-9)  # [M]

    block_int_ratio = (
        (block_amax / token_max.unsqueeze(-1) * ratio_max)
        .round()
        .clamp_(0, ratio_max)
        .to(torch.int16)
    )
    a_global = (token_max / qmax / ratio_max).to(torch.float16)

    actual_scale = block_amax / qmax  # [M, num_blocks]
    x_int = (
        (x_blocks / actual_scale.unsqueeze(-1))
        .round()
        .clamp_(-(qmax + 1), qmax)
        .to(torch.int8)
    )
    A_packed = pack_int4(x_int.reshape(M, K))
    return A_packed, block_int_ratio, a_global


def quantize_weight_per_channel_int4(
    W: torch.Tensor,  # [N, K] fp16
    qmax: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (W_packed_uint8, b_scales_fp16). Per-channel symmetric INT4."""
    amax = W.abs().amax(dim=1).clamp_(min=1e-9)  # [N]
    b_scales = (amax / qmax).to(torch.float16)
    W_int = (
        (W.float() / b_scales.float().unsqueeze(-1))
        .round()
        .clamp_(-(qmax + 1), qmax)
        .to(torch.int8)
    )
    W_packed = pack_int4(W_int)
    return W_packed, b_scales


# ─── Sanity test against fp64 ground truth ───────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)
    M, K, N = 64, 18944, 3584
    block_size = 128

    # Synthetic activation with outliers
    x_fp = torch.randn(M, K) * 0.02
    outlier_chans = torch.rand(K) < 0.05
    x_fp[:, outlier_chans] *= 8.0
    W_fp = torch.randn(N, K) * 0.02

    # Quantize both
    A_packed, ratio, a_global = quantize_block_int_ratio(x_fp, block_size)
    W_packed, b_scales = quantize_weight_per_channel_int4(W_fp)

    # Reference output
    y = tbsgemm_w4a4_blockint_ref(
        A_packed, W_packed, ratio, a_global, b_scales, block_size
    )

    # Equivalent "naive fake quant" output (per-(token,block) fp scale)
    A_int = unpack_int4(A_packed).to(torch.float32)
    W_int = unpack_int4(W_packed).to(torch.float32)
    block_amax = (
        x_fp.float()
        .reshape(M, K // block_size, block_size)
        .abs()
        .amax(dim=-1)
        .clamp_(min=1e-9)
    )
    actual_scale = block_amax / 7
    y_naive = torch.zeros(M, N, dtype=torch.float64)
    for g in range(K // block_size):
        ks, ke = g * block_size, (g + 1) * block_size
        partial = (
            A_int[:, ks:ke].to(torch.float64) @ W_int[:, ks:ke].to(torch.float64).T
        )
        y_naive += partial * actual_scale[:, g : g + 1].to(torch.float64)
    y_naive = (y_naive * b_scales.float().view(1, -1).to(torch.float64)).to(
        torch.float16
    )

    diff = (y.float() - y_naive.float()).abs()
    print(f"[ref] M={M}, K={K}, N={N}, block_size={block_size}")
    print(f"  output shape {tuple(y.shape)}, dtype {y.dtype}")
    print(
        f"  vs naive fake_quant: mean abs diff = {diff.mean().item():.6f}, max = {diff.max().item():.6f}"
    )
    print(f"  output norm = {y.float().abs().mean().item():.6f}")
    print(
        f"  ratio range: min={ratio.min().item()}, max={ratio.max().item()}, "
        f"a_global range: {a_global.min().item():.6e}..{a_global.max().item():.6e}"
    )
