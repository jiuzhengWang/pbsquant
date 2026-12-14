"""Low-level wrappers around the compiled ``_CUDA`` extension.

Lives in a non-``__init__`` module so that ``nn/`` and ``functional/`` can
import from here without hitting the partial-init problem when
``e2e.quarot`` is being loaded.
"""

import torch

from . import _CUDA


class ShapeHandler:
    def __init__(self, x: torch.Tensor):
        self.size_excl_last = x.numel() // x.shape[-1]
        self.shape_excl_last = tuple(x.shape[:-1])

    def flatten(self, x: torch.Tensor):
        return x.view(self.size_excl_last, -1)

    def unflatten(self, x: torch.Tensor):
        return x.view(self.shape_excl_last + (-1,))

    def unflatten_scale(self, x: torch.Tensor):
        return x.view(self.shape_excl_last)


def _flatten_last_dim_and_return_shape(x: torch.Tensor):
    shape_excl_last = x.shape[:-1]
    x = x.view(-1, x.shape[-1])
    return x, shape_excl_last


def matmul(A, B):
    assert A.shape[-1] % 32 == 0, f"A.shape[-1]: {A.shape[-1]} must be a multiple of 32"
    A, A_shape_excl_last = _flatten_last_dim_and_return_shape(A)
    B, B_shape_excl_last = _flatten_last_dim_and_return_shape(B)
    return _CUDA.matmul(A, B).view(*A_shape_excl_last, *B_shape_excl_last)


def sym_quant(x, scale):
    assert x.dtype == scale.dtype == torch.float16
    x, x_shape_excl_last = _flatten_last_dim_and_return_shape(x)
    return _CUDA.sym_quant(x, scale.view(-1)).view(*x_shape_excl_last, -1)


def sym_dequant(q, scale_row, scale_col, bits=32):
    assert q.dtype == torch.int32
    assert scale_row.dtype == scale_col.dtype == torch.float16
    q, q_shape_excl_last = _flatten_last_dim_and_return_shape(q)
    return _CUDA.sym_dequant(q, scale_row.view(-1), scale_col, bits).view(
        *q_shape_excl_last, -1
    )


class PackedQuantizedTensor:
    def __init__(self, quantized_x: torch.Tensor, scales_x: torch.Tensor):
        self.quantized_x = quantized_x
        self.scales_x = scales_x

    def size(self):
        return self.quantized_x.size()

    @property
    def device(self):
        return self.quantized_x.device

    @property
    def dtype(self):
        return self.quantized_x.dtype
