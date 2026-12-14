"""Per-token range-factor computation for down_proj diagnostics.

Computes R_full, R_worst, R_avg per token for a batched activation `x` and
a fixed down_proj weight `W`. Theory predicts R_avg <= R_full <= R_worst.

All Hadamard transforms reuse fake_quant.hadamard_utils. Block H is
hadamard_transform_safe over the last dim (b=128 power-of-2). Full H
uses matmul_hadU_cuda with the K=28 Kronecker decomposition for
Llama-3.1's intermediate dim 14336.
"""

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
def precompute_layer_constants(
    W: torch.Tensor,
    block_size: int = 128,
    eps: float = 1e-30,
) -> dict:
    """Compute and cache per-layer constants for one down_proj weight.

    Args:
        W: down_proj weight, shape [out, in]. NOT mutated.
        block_size: input-dim block size b.
        eps: numerical floor for u-normalization.

    Returns dict with:
        u:          [n_blocks] fp32 — block weight-energy probability on `W.device`.
        hadK_full:  Kronecker tail (typed/device-matched on demand) for matmul_hadU_cuda.
        K_full:     int.
        n_blocks:   int.
        block_size: int.
        d:          int (= in).
    """
    assert W.dim() == 2, f"W must be 2D [out, in], got {tuple(W.shape)}"
    out_features, d = W.shape
    assert d % block_size == 0, f"in_dim {d} not divisible by block_size {block_size}"
    n_blocks = d // block_size

    # Counter-rotation: block H along input dim, exactly mirroring
    # apply_exact_had_to_linear(..., had_dim=block_size, output=False) at
    # fake_quant/hadamard_utils.py:184-189.
    W_fp32 = W.detach().float()
    W_had = hadamard_transform_safe(
        W_fp32.reshape(out_features, n_blocks, block_size).contiguous(),
        scale=1.0 / math.sqrt(block_size),
    )  # [out, n, b]

    # Block weight energy and probability
    w_j = W_had.pow(2).sum(dim=(0, 2))  # [n_blocks]
    W_total = w_j.sum().clamp_min(eps)
    u = (w_j / W_total).contiguous()

    hadK_full, K_full = get_hadK(d)

    # Free intermediates
    del W_fp32, W_had, w_j

    return {
        "u": u,
        "hadK_full": hadK_full,
        "K_full": int(K_full),
        "n_blocks": int(n_blocks),
        "block_size": int(block_size),
        "d": int(d),
    }


@torch.no_grad()
def compute_range_factors(
    x: torch.Tensor,
    consts: dict,
    eps: float = 1e-30,
    check_invariants: bool = True,
) -> dict:
    """Compute per-token R_full, R_worst, R_avg.

    Args:
        x: activation, shape [..., d]. Any leading dims; flattened to [N, d].
        consts: output of `precompute_layer_constants`.
        eps: floor for division.
        check_invariants: assert R_avg <= R_worst (theoretical, indexing sanity).

    Returns dict with R_full / R_worst / R_avg, each shape [N] fp32.
    """
    u = consts["u"]
    hadK_full = consts["hadK_full"]
    K_full = consts["K_full"]
    n = consts["n_blocks"]
    b = consts["block_size"]
    d = consts["d"]

    assert x.shape[-1] == d, f"x last dim {x.shape[-1]} != d {d}"
    device = x.device
    if u.device != device:
        u = u.to(device)
    consts["u"] = u  # cache the moved tensor for next call

    # Flatten leading dims
    x32 = x.contiguous().view(-1, d).float()  # [N, d]

    # --- Block-level quantities ---
    x_block = x32.view(-1, n, b)  # [N, n, b]
    a = x_block.pow(2).sum(dim=-1)  # [N, n]
    A = a.sum(dim=-1, keepdim=True).clamp_min(eps)  # [N, 1]
    p = a / A  # [N, n]

    # Block H along last dim
    x_rot = hadamard_transform_safe(
        x_block.contiguous(), scale=1.0 / math.sqrt(b)
    )  # [N, n, b]
    max_blk = x_rot.abs().amax(dim=-1)  # [N, n]

    a_safe = a.clamp_min(eps)
    beta_j = b * max_blk.pow(2) / a_safe  # [N, n]
    s = p * beta_j  # [N, n]
    # Zero-energy block contributes zero to expected/worst distortion.
    s = torch.where(a > eps, s, torch.zeros_like(s))

    R_worst = n * s.amax(dim=-1)  # [N]
    R_avg = n * (u.unsqueeze(0) * s).sum(dim=-1)  # [N]

    # --- Full-d Hadamard ---
    # matmul_hadU_cuda is norm-preserving (Parseval) for the d=14336 case
    # via H_28 ⊗ H_512 / sqrt(d).
    if hadK_full is not None:
        hadK_full = hadK_full.to(device=device, dtype=x32.dtype)
        consts["hadK_full"] = hadK_full
    x_full = matmul_hadU_cuda(x32, hadK_full, K_full)  # [N, d]
    max_F = x_full.abs().amax(dim=-1)  # [N]
    x_norm2 = x32.pow(2).sum(dim=-1).clamp_min(eps)  # [N]
    R_full = d * max_F.pow(2) / x_norm2  # [N]

    if check_invariants:
        # Theory: R_avg <= R_worst exactly (avg <= max). Tolerate fp32 ulp.
        diff = R_avg - R_worst
        max_violation = diff.amax().item()
        assert max_violation <= 1e-4, (
            f"R_avg <= R_worst invariant violated: max(R_avg - R_worst) = "
            f"{max_violation}. Indicates an indexing/scaling bug."
        )

    return {
        "R_full": R_full.contiguous(),
        "R_worst": R_worst.contiguous(),
        "R_avg": R_avg.contiguous(),
    }
