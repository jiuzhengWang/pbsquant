import torch

import tbsgemm_ops
from .._core import PackedQuantizedTensor, matmul, sym_dequant
from ..functional import pack_i4


class Linear4bit(torch.nn.Module):
    """QuaRot-style symmetric per-channel 4-bit linear layer.

    Forward dispatches to one of two paths:

      * ``M ≤ 8`` (decode): ``tbsgemm_ops.tbs_int4_gemv`` — a single fused
        kernel doing INT4 dp4a + fp32 epilogue → fp16, ~2-4× faster than
        the QuaRot two-step path on the q/k/v/o/up/gate shapes.
      * ``M > 8`` (prefill / batched): ``quarot._CUDA.matmul`` (CUTLASS
        INT4 GEMM) + ``quarot._CUDA.sym_dequant``, which is what tensor
        cores like.

    A class-level ``use_fused_gemv`` flag is provided for A/B comparisons
    (set to False to force the two-step path everywhere).
    """

    # Class-level toggles — flip to False to A/B against the original path.
    use_fused_gemv: bool = True
    # Kernel only handles M ∈ {1, 2, 4, 8} (CtaM template instantiations).
    fused_gemv_max_m: int = 8

    def __init__(self, in_features, out_features, bias=False, dtype=torch.float16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_scales",
            torch.zeros((self.out_features, 1), requires_grad=False),
        )
        self.register_buffer(
            "weight",
            torch.randint(
                1,
                7,
                (self.out_features, self.in_features // 2),
                dtype=torch.uint8,
                requires_grad=False,
            ),
        )
        if bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=dtype))
        else:
            self.bias = None

    def forward(self, x):
        assert isinstance(
            x, PackedQuantizedTensor
        ), f"Linear4bit expects PackedQuantizedTensor input, got {type(x)}"
        q, scales_x = x.quantized_x, x.scales_x

        # Flatten leading dims for 2D kernel API.
        leading = q.shape[:-1]
        q_2d = q.reshape(-1, q.shape[-1])
        scales_x_1d = scales_x.reshape(-1)
        M = q_2d.shape[0]

        # Pick the path. The fused GeMV only handles M ∈ {1, 2, 4, 8}.
        if self.use_fused_gemv and M in (1, 2, 4, 8) and self.out_features % 4 == 0:
            out = torch.empty(
                M, self.out_features, dtype=torch.float16, device=q_2d.device
            )
            tbsgemm_ops.tbs_int4_gemv(
                out, q_2d, self.weight, scales_x_1d, self.weight_scales, self.bias
            )
            return out.view(*leading, self.out_features)

        # Fallback: CUTLASS INT4 GEMM + sym_dequant (original QuaRot path).
        y_int = matmul(q, self.weight)
        if self.bias is not None:
            return sym_dequant(y_int, scales_x, self.weight_scales) + self.bias
        return sym_dequant(y_int, scales_x, self.weight_scales)

    @staticmethod
    def from_float(module: torch.nn.Linear, weight_scales=None):
        """Build a Linear4bit from a fp16 nn.Linear and optional GPTQ scales.

        When ``weight_scales`` is None the buffers stay at their init values
        (random); the caller is expected to overwrite them later
        (e.g. while constructing a state_dict before load).
        """
        weight_matrix = module.weight.data
        int_module = Linear4bit(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            dtype=weight_matrix.dtype,
        ).to(weight_matrix.dtype)
        if weight_scales is not None:
            assert weight_scales.shape == (
                module.out_features,
                1,
            ), "weight_scales must be (out_features, 1)"
            weight_matrix = weight_matrix.cuda()
            int_module.weight_scales.copy_(weight_scales.to(weight_matrix.dtype))
            int_rounded_weight = (weight_matrix / weight_scales.cuda()).round()
            int_module.weight.copy_(pack_i4(int_rounded_weight.to(torch.int8)).cpu())
            if module.bias is not None:
                int_module.bias.copy_(module.bias)
        return int_module
