import torch

from .._core import PackedQuantizedTensor, sym_quant
from .. import _CUDA


class Quantizer(torch.nn.Module):
    """Per-token symmetric INT4 quantizer (QuaRot-style).

    Uses ``e2e.quarot._CUDA.fused_sym_quant_pack`` — a single CUDA kernel
    that fuses ``absmax + scale + sym_quant + pack`` for per-token INT4.
    Replaces the original PyTorch op chain
    (``torch.max(torch.abs(x), -1) / 7 → .to(fp16) → sym_quant``) which
    cost ~100 μs per call due to the unfused reductions; the fused kernel
    runs in ~10 μs at K=4096 / M=1.

    A ``use_fused`` class attribute is provided for A/B comparison; the
    PyTorch fallback path is preserved (and matches the upstream QuaRot
    behavior bit-for-bit modulo last-bit fp16 rounding).
    """

    # Class-level flag — toggled to False in tests/benchmarks for A/B.
    use_fused: bool = True

    def __init__(self, input_clip_ratio: float = 1.0):
        super().__init__()
        self.input_clip_ratio = input_clip_ratio

    def forward(self, x):
        if self.use_fused:
            # ── Fused single-kernel path ──
            # Flatten leading dims to 2D for the kernel; reshape result back.
            leading = x.shape[:-1]
            x_2d = x.reshape(-1, x.shape[-1]).contiguous()
            x_packed_2d, scales_2d = _CUDA.fused_sym_quant_pack(
                x_2d, float(self.input_clip_ratio)
            )
            x_packed = x_packed_2d.reshape(*leading, -1)
            scales = scales_2d.reshape(*leading, 1)
            return PackedQuantizedTensor(x_packed, scales)
        else:
            # ── Reference PyTorch chain (kept for A/B comparison) ──
            scales_x = (torch.max(torch.abs(x), dim=-1)[0].unsqueeze(1) / 7).to(
                torch.float16
            ) * self.input_clip_ratio
            quantized_x = sym_quant(x, scales_x)
            return PackedQuantizedTensor(quantized_x, scales_x)
