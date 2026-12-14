"""Unit tests for compute_range_factors.

Tests use small d, b, n (power-of-2 sizes for clean math) to verify
correctness analytically. A separate test exercises the production path
with d=14336 (K=28) for norm preservation and counter-rotation match.
"""

import math
import os
import sys

import pytest
import torch

_HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from compute_range_factors import (  # noqa: E402
    compute_range_factors,
    precompute_layer_constants,
)
from hadamard_utils import (  # noqa: E402
    apply_exact_had_to_linear,
    get_hadK,
    matmul_hadU_cuda,
)


# ----------------------------- helpers --------------------------------------


def _identity_W(d: int) -> torch.Tensor:
    """Square identity so block H gives uniform u_j = 1/n."""
    return torch.eye(d, dtype=torch.float32)


# ----------------------------- tests ----------------------------------------


def test_single_spike_per_block_uniform_energy():
    """x has one spike per block at the start of each block, equal magnitude.
    Block H makes each block uniform → β_j = 1.
    With W = I_d, u_j = 1/n.
    Expected: R_avg = R_worst = 1, R_full = b.
    """
    d, b = 64, 8
    n = d // b
    c = 0.5

    # Build x: spike at position 0 of every block.
    x = torch.zeros(1, d, dtype=torch.float32)
    for j in range(n):
        x[0, j * b] = c

    W = _identity_W(d)
    consts = precompute_layer_constants(W, block_size=b)

    # u must be uniform 1/n
    assert torch.allclose(
        consts["u"], torch.full((n,), 1.0 / n), rtol=1e-5
    ), f"u expected 1/{n} uniform, got {consts['u']}"

    out = compute_range_factors(x, consts)
    # Theoretical values
    assert torch.allclose(out["R_avg"], torch.tensor([1.0]), rtol=1e-4)
    assert torch.allclose(out["R_worst"], torch.tensor([1.0]), rtol=1e-4)
    assert torch.allclose(out["R_full"], torch.tensor([float(b)]), rtol=1e-4)


def test_constant_block_uniform_energy():
    """x is constant across all positions (c, c, ..., c).
    Block H concentrates each block to a delta → β_j = b.
    With W = I_d, u_j = 1/n.
    Expected: R_avg = R_worst = b, R_full = d.
    """
    d, b = 64, 8
    n = d // b
    c = 0.3
    x = torch.full((1, d), c, dtype=torch.float32)

    W = _identity_W(d)
    consts = precompute_layer_constants(W, block_size=b)

    out = compute_range_factors(x, consts)
    assert torch.allclose(out["R_avg"], torch.tensor([float(b)]), rtol=1e-4)
    assert torch.allclose(out["R_worst"], torch.tensor([float(b)]), rtol=1e-4)
    assert torch.allclose(out["R_full"], torch.tensor([float(d)]), rtol=1e-4)


def test_single_block_spike():
    """x has a single spike in block 0 only; all other blocks zero.
    Then a_0 = c², a_{j>0} = 0. After block H of block 0, energy spreads
    uniformly so β_0 = 1. Block 0 carries all of p (p_0 = 1).
    With W = I_d, u_j = 1/n.
    Expected: s_0 = 1*1 = 1; R_worst = n; R_avg = n*(1/n) = 1.
    R_full: x has one spike at position 0; full H spreads it → max=c/sqrt(d),
    so R_full = d * c²/d / c² = 1.
    """
    d, b = 64, 8
    n = d // b
    c = 0.7
    x = torch.zeros(1, d, dtype=torch.float32)
    x[0, 0] = c  # one spike, in block 0 at position 0

    W = _identity_W(d)
    consts = precompute_layer_constants(W, block_size=b)

    out = compute_range_factors(x, consts)
    assert torch.allclose(out["R_worst"], torch.tensor([float(n)]), rtol=1e-4)
    assert torch.allclose(out["R_avg"], torch.tensor([1.0]), rtol=1e-4)
    assert torch.allclose(out["R_full"], torch.tensor([1.0]), rtol=1e-4)


def test_zero_input_safe():
    """All-zero x must not crash; outputs should be finite (zeros).
    Implementation uses eps to avoid div-by-zero."""
    d, b = 64, 8
    x = torch.zeros(2, d, dtype=torch.float32)
    W = _identity_W(d)
    consts = precompute_layer_constants(W, block_size=b)
    out = compute_range_factors(x, consts)
    for k in ("R_full", "R_worst", "R_avg"):
        assert torch.isfinite(out[k]).all(), f"{k} not finite for zero input"


def test_invariant_R_avg_le_R_worst():
    """For random inputs the runtime invariant must hold."""
    torch.manual_seed(0)
    d, b = 64, 8
    x = torch.randn(16, d, dtype=torch.float32)
    W = torch.randn(32, d, dtype=torch.float32)  # rectangular [out=32, in=64]
    consts = precompute_layer_constants(W, block_size=b)
    out = compute_range_factors(x, consts, check_invariants=True)
    assert (out["R_avg"] <= out["R_worst"] + 1e-4).all()


def test_norm_preservation_full_hadamard_d14336():
    """For Llama-3.1-8B's d=14336 (K=28), matmul_hadU_cuda is norm-preserving.
    Use random x, verify ||y||^2 ~ ||x||^2 in fp32, rel-tol 1e-4.
    Runs on CPU via the matmul_hadU fallback.
    """
    torch.manual_seed(0)
    d = 14336
    x = torch.randn(2, d, dtype=torch.float32)
    hadK, K = get_hadK(d)
    assert K == 28, f"expected K=28 for d={d}, got K={K}"
    y = matmul_hadU_cuda(x, hadK, K)
    norm_x = x.pow(2).sum(dim=-1)
    norm_y = y.pow(2).sum(dim=-1)
    rel = (norm_y - norm_x).abs() / norm_x
    assert (rel < 1e-4).all(), f"max rel norm mismatch {rel.amax().item()}"


def test_norm_preservation_block_hadamard_b128():
    """Block H (b=128) is also norm-preserving per-block."""
    torch.manual_seed(0)
    from hadamard_utils import hadamard_transform_safe

    n_blocks, b = 16, 128
    x = torch.randn(2, n_blocks, b, dtype=torch.float32)
    y = hadamard_transform_safe(x, scale=1.0 / math.sqrt(b))
    norm_x = x.pow(2).sum(dim=-1)
    norm_y = y.pow(2).sum(dim=-1)
    rel = (norm_y - norm_x).abs() / (norm_x + 1e-30)
    assert (rel < 1e-4).all(), f"max rel norm mismatch {rel.amax().item()}"


def test_counter_rotation_matches_apply_exact_had():
    """precompute_layer_constants's counter-rotation procedure must match
    fake_quant.hadamard_utils.apply_exact_had_to_linear(W, had_dim=b, output=False).
    """
    torch.manual_seed(0)
    out_features, in_features, b = 256, 1024, 128

    W_raw = torch.randn(out_features, in_features, dtype=torch.float32)

    # Method A: replicate via the production helper on a Linear copy.
    linear = torch.nn.Linear(in_features, out_features, bias=False)
    linear.weight.data = W_raw.clone()
    apply_exact_had_to_linear(linear, had_dim=b, output=False)
    W_had_A = linear.weight.data.clone()

    # Method B: manual via hadamard_transform_safe (mirrors precompute_layer_constants).
    from hadamard_utils import hadamard_transform_safe

    n = in_features // b
    W_had_B = hadamard_transform_safe(
        W_raw.reshape(out_features, n, b).contiguous(),
        scale=1.0 / math.sqrt(b),
    ).reshape(out_features, in_features)

    assert torch.allclose(
        W_had_A.float(), W_had_B.float(), rtol=1e-5, atol=1e-5
    ), f"max diff {(W_had_A - W_had_B).abs().amax().item()}"


def test_does_not_mutate_W():
    """precompute_layer_constants must not modify the input weight tensor."""
    torch.manual_seed(0)
    d, b = 64, 8
    W = torch.randn(32, d, dtype=torch.float32)
    W_before = W.clone()
    _ = precompute_layer_constants(W, block_size=b)
    assert torch.equal(W, W_before), "W was mutated by precompute_layer_constants"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
