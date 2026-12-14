"""Bundled QuaRot Python package (extracted from the QuaRot repo).

The package is named ``e2e.quarot`` so it does not collide with an external
``quarot`` install. Internal imports are relative; the CUDA kernels are
compiled into ``e2e.quarot._CUDA`` (see ``e2e/quarot/kernels`` and
``setup.py``).
"""

# Order matters: ``import torch`` first so the linker can find libc10.so/
# libtorch_cpu.so before we dlopen ``_CUDA``. ``_core`` does the torch
# import + the actual ``from . import _CUDA``, so importing it first
# kicks the chain in the right order.
from . import _core  # noqa: F401  — must come before nn/functional
from . import _CUDA, functional, nn  # noqa: F401
from ._core import (
    PackedQuantizedTensor,
    ShapeHandler,
    matmul,
    sym_dequant,
    sym_quant,
)

__all__ = [
    "matmul",  # int4 matmul
    "sym_quant",
    "sym_dequant",
    "PackedQuantizedTensor",
    "ShapeHandler",
]
