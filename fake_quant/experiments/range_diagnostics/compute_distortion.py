import math
import os
import sys

import torch

_HERE = os.path.abspath(os.path.dirname(__file__))
_FAKE_QUANT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _FAKE_QUANT not in sys.path:
    sys.path.insert(0, _FAKE_QUANT)

from hadamard_utils import (  # noqa: E402
    get_hadK,
    hadamard_transform_safe,
    matmul_hadU_cuda,
)


@torch.no_grad()
def precompute_distortion_constants(
    W: torch.Tensor, block_size: int = 128
) -> dict:
    assert W.dim() == 2
    out_features, d = W.shape
    assert d % block_size == 0
    n_blocks = d // block_size

    W32 = W.detach().float().contiguous()
    W_block = hadamard_transform_safe(
        W32.reshape(out_features, n_blocks, block_size).contiguous(),
        scale=1.0 / math.sqrt(block_size),
    ).reshape(out_features, d)
    hadK_full, K_full = get_hadK(d)
    W_full = matmul_hadU_cuda(W32, hadK_full, K_full)

    constants = {
        "W_full": W_full,
        "W_block": W_block,
        "W_full_energy": W_full.pow(2).sum(),
        "W_block_energy": W_block.pow(2).sum(),
        "W_block_group_energy": W_block.reshape(
            out_features, n_blocks, block_size
        )
        .pow(2)
        .sum(dim=(0, 2)),
        "W_energy": W32.pow(2).sum(),
        "hadK_full": hadK_full,
        "K_full": int(K_full),
        "n_blocks": n_blocks,
        "block_size": block_size,
        "d": d,
    }
    return constants


@torch.no_grad()
def _quantize_rows(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = z.abs().amax(dim=-1, keepdim=True) / 7.0
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = (z / safe_scale).round().clamp(-8, 7)
    return q * safe_scale, scale


@torch.no_grad()
def _quantize_blocks(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = z.abs().amax(dim=-1, keepdim=True) / 7.0
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = (z / safe_scale).round().clamp(-8, 7)
    return q * safe_scale, scale


@torch.no_grad()
def _output_error(z_hat: torch.Tensor, z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return ((z_hat - z) @ W.T).square().sum(dim=-1)


@torch.no_grad()
def _compute_chunk(x: torch.Tensor, constants: dict) -> dict:
    n = constants["n_blocks"]
    b = constants["block_size"]
    d = constants["d"]
    hadK_full = constants["hadK_full"]
    K_full = constants["K_full"]

    z_full = matmul_hadU_cuda(x, hadK_full, K_full)
    z_block = hadamard_transform_safe(
        x.reshape(-1, n, b).contiguous(), scale=1.0 / math.sqrt(b)
    )

    z_full_q, scale_full = _quantize_rows(z_full)
    z_shared_q, scale_shared = _quantize_rows(z_block.reshape(-1, d))
    z_shared_q = z_shared_q.reshape_as(z_block)
    z_block_q, scale_block = _quantize_blocks(z_block)

    D_QR = scale_full.squeeze(-1).square() * constants["W_full_energy"] / 12.0
    D_PBR = scale_shared.squeeze(-1).square() * constants["W_block_energy"] / 12.0
    D_PBS = (
        scale_block.squeeze(-1).square()
        * constants["W_block_group_energy"]
    ).sum(dim=-1) / 12.0

    E_QR = _output_error(z_full_q, z_full, constants["W_full"])
    E_PBR = _output_error(
        z_shared_q.reshape(-1, d), z_block.reshape(-1, d), constants["W_block"]
    )
    E_PBS = _output_error(
        z_block_q.reshape(-1, d), z_block.reshape(-1, d), constants["W_block"]
    )

    return {
        "D_QR": D_QR,
        "D_PBR": D_PBR,
        "D_PBS": D_PBS,
        "E_QR": E_QR,
        "E_PBR": E_PBR,
        "E_PBS": E_PBS,
    }


@torch.no_grad()
def compute_distortion(
    x: torch.Tensor, constants: dict, chunk_size: int = 256
) -> dict:
    d = constants["d"]
    assert x.shape[-1] == d
    assert chunk_size > 0
    x32 = x.contiguous().reshape(-1, d).float()
    outputs = []
    for chunk in x32.split(chunk_size, dim=0):
        outputs.append(_compute_chunk(chunk, constants))
    return {
        key: torch.cat([out[key] for out in outputs], dim=0).contiguous()
        for key in outputs[0]
    }
