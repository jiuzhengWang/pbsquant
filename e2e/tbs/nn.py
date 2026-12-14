"""TBS-int real-quantization layer for ``down_proj``.

Forward path (per-token, per-block):

  1. Block-wise Hadamard along ``in_features`` (block_size = 128).
  2. Per-(token, block) absmax → INT4 packed input + INT16 ratio + per-token
     fp32 amplifier ``a_global``.
  3. ``tbsgemm_ops.tbsgemm_w4a4_blockint`` does INT4 GEMM with INT-ratio-scaled
     INT32 accumulator + per-token / per-channel epilogue, returns FP16.

This mirrors the fake-quant TBS-int "intratio" path in
``fake_quant/quant_utils.py:_forward_block_quant`` but the kernel does the
real INT4 mainloop instead of an FP32 simulation.

Weights are quantized offline (per-channel symmetric INT4) and stored as
``weight`` (uint8 packed) and ``b_scales`` (fp32, [N]).
"""

from __future__ import annotations

import math

import torch

import tbsgemm_ops
from .. import quarot

try:
    import fast_hadamard_transform
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "TbsIntDownProj requires fast-hadamard-transform. "
        "Install via: uv pip install fast-hadamard-transform"
    ) from e


# Block size is hardcoded to 128 (matches w4a4_blockint kernel and the
# fake-quant TBS-int default for Llama-2/3 down_proj).
BLOCK_SIZE = 128

# 10-bit INT16 amplifier. Matches fake_quant default and keeps the INT32 acc
# safe up to K ≈ 18944 (see docs/w4a4_blockint_kernel.md).
RATIO_MAX = 1023


def _pack_int4_fast(x_int8: torch.Tensor) -> torch.Tensor:
    """[M, K] int8 (in [-8, 7]) → [M, K/2] uint8, no host sync.

    The two's-complement bit pattern is preserved by ``& 0x0F`` (e.g.
    int8(-1) = 0xFF → 0x0F = uint4(-1)), so we avoid the assert + cpu-sync
    in ``quarot.functional.pack_i4``.
    """
    x_u8 = (x_int8 & 0x0F).to(torch.uint8)
    return x_u8[:, 0::2] | (x_u8[:, 1::2] << 4)


class TbsIntDownProj(torch.nn.Module):
    """W4A4 down_proj with per-(token, block=128) integer-ratio quantization.

    Buffers:
        weight:   [out_features, in_features // 2]  uint8 (INT4 packed, row-major)
        b_scales: [out_features]                     fp32 (per-channel weight scale)
        bias:     [out_features]                     fp16  (optional, only if bias=True)
    """

    block_size: int = BLOCK_SIZE
    ratio_max: int = RATIO_MAX

    # When True, use the fused CUDA kernel ``tbsgemm_ops.tbs_int_quant_pack``.
    # When False, fall back to the PyTorch op chain (kept for A/B comparison).
    use_fused_quant: bool = True

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        assert (
            in_features % self.block_size == 0
        ), f"in_features={in_features} must be a multiple of block_size={self.block_size}"
        # 16-byte alignment requirement of the kernel: K/2 must be % 16 == 0.
        assert (in_features // 2) % 16 == 0, (
            f"in_features/2 ({in_features // 2}) must be a multiple of 16 "
            "(kernel requires 16-byte aligned packed K stride)"
        )

        self.in_features = in_features
        self.out_features = out_features
        self.num_blocks = in_features // self.block_size

        # INT4 packed weight (initialized to dummy random — will be filled by
        # checkpoint load or .from_float).
        self.register_buffer(
            "weight",
            torch.randint(0, 256, (out_features, in_features // 2), dtype=torch.uint8),
        )
        # Per-channel weight scale (fp32, kernel requirement).
        self.register_buffer("b_scales", torch.zeros(out_features, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"block_size={self.block_size}, ratio_max={self.ratio_max}, "
            f"bias={self.bias is not None}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., in_features] fp16/bf16 → [..., out_features] (same dtype)."""
        x_dtype = x.dtype
        init_shape = x.shape
        in_features = init_shape[-1]
        assert (
            in_features == self.in_features
        ), f"Expected last-dim {self.in_features}, got {in_features}"

        bs = self.block_size
        nb = self.num_blocks

        # Flatten leading dims into M.
        x = x.reshape(-1, in_features)
        M = x.shape[0]
        assert M >= 1, "TbsIntDownProj: empty input"

        if self.use_fused_quant:
            # ── Fused: block-H + per-(token,block) absmax + INT-ratio + INT4 pack
            #          → one kernel call. See tbsgemm_ops/tbs_int_quant/kernel.cu. ──
            x_packed, block_int_ratio, a_global = tbsgemm_ops.tbs_int_quant_pack(
                x.contiguous(), ratio_max=self.ratio_max
            )
        else:
            # ── Reference path: PyTorch op chain (kept for A/B comparison) ──
            # 1. Block-wise Hadamard rotation (block_size=128)
            x_blk = x.view(M, nb, bs).contiguous()
            x_blk = fast_hadamard_transform.hadamard_transform(
                x_blk, scale=1.0 / math.sqrt(bs)
            )
            # 2. Per-(token, block) absmax INT4 quantization
            x_blk_f32 = x_blk.float()
            block_amax = x_blk_f32.abs().amax(dim=-1).clamp_(min=1e-9)
            token_max = block_amax.amax(dim=-1).clamp_(min=1e-9)
            qmax = 7.0
            R = float(self.ratio_max)
            block_int_ratio = (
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
            ).view(M, in_features)
            x_packed = _pack_int4_fast(x_int).contiguous()

        # ── 3. Fused INT4 GEMM with per-(token, block) INT16 ratio ──
        out = torch.empty(M, self.out_features, dtype=torch.float16, device=x.device)
        bias_arg = self.bias if self.bias is not None else None
        tbsgemm_ops.tbsgemm_w4a4_blockint(
            out,
            x_packed,
            self.weight,
            block_int_ratio,
            a_global,
            self.b_scales,
            self.block_size,
            bias_arg,
        )

        out = out.view(*init_shape[:-1], self.out_features)
        if out.dtype != x_dtype:
            out = out.to(x_dtype)
        return out

    @staticmethod
    def from_float(
        module: torch.nn.Linear,
        weight_scales: torch.Tensor | None = None,
    ) -> "TbsIntDownProj":
        """Build a TbsIntDownProj from a fp16 ``nn.Linear`` and (optional) GPTQ
        per-channel scales.

        ``weight_scales`` is shape ``[out_features, 1]`` (matches QuaRot's
        ``WeightQuantizer.scale``). If None, buffers are left as their init
        values for later state_dict load.
        """
        new = TbsIntDownProj(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        )
        if weight_scales is not None:
            assert weight_scales.shape == (
                module.out_features,
                1,
            ), "weight_scales must be (out_features, 1)"
            W = module.weight.data.cuda()
            scale = weight_scales.cuda().to(W.dtype)
            int_rounded = (W / scale).round()  # [N, K] in [-8, 7]
            # quarot.functional.pack_i4 has the offline-time sanity asserts.
            new.weight.copy_(
                quarot.functional.pack_i4(int_rounded.to(torch.int8)).cpu()
            )
            new.b_scales.copy_(scale.view(-1).to(torch.float32).cpu())
            if module.bias is not None:
                new.bias.copy_(module.bias.to(torch.float16))
        return new
