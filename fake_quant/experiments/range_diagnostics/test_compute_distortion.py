import os
import sys

import pytest
import torch

_HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..")))

from compute_distortion import (  # noqa: E402
    _quantize_blocks,
    _quantize_rows,
    compute_distortion,
    precompute_distortion_constants,
)
from compute_range_factors import (  # noqa: E402
    compute_range_factors,
    precompute_layer_constants,
)
from hadamard_utils import hadamard_transform_safe, matmul_hadU_cuda  # noqa: E402


def test_surrogate_matches_range_factor_decomposition():
    torch.manual_seed(0)
    d, b, out_features = 64, 8, 32
    x = torch.randn(5, d)
    W = torch.randn(out_features, d)
    constants = precompute_distortion_constants(W, block_size=b)
    measured = compute_distortion(x, constants, chunk_size=2)

    range_constants = precompute_layer_constants(W, block_size=b)
    ranges = compute_range_factors(x, range_constants)
    A = x.pow(2).sum(dim=-1)
    C = A * constants["W_energy"] / (12.0 * 7.0**2 * d)

    torch.testing.assert_close(measured["D_QR"], C * ranges["R_full"], rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(measured["D_PBR"], C * ranges["R_worst"], rtol=1e-4, atol=1e-7)
    torch.testing.assert_close(measured["D_PBS"], C * ranges["R_avg"], rtol=1e-4, atol=1e-7)


def test_identity_weight_measured_error_matches_activation_error():
    torch.manual_seed(1)
    d, b = 64, 8
    x = torch.randn(3, d)
    W = torch.eye(d)
    constants = precompute_distortion_constants(W, block_size=b)
    measured = compute_distortion(x, constants, chunk_size=3)

    z_full = matmul_hadU_cuda(x, constants["hadK_full"], constants["K_full"])
    z_full_q, _ = _quantize_rows(z_full)
    expected_qr = (z_full_q - z_full).square().sum(dim=-1)

    z_block = hadamard_transform_safe(
        x.reshape(-1, d // b, b), scale=1.0 / (b**0.5)
    )
    z_shared_q, _ = _quantize_rows(z_block.reshape(-1, d))
    z_block_q, _ = _quantize_blocks(z_block)

    torch.testing.assert_close(measured["E_QR"], expected_qr, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        measured["E_PBR"],
        (z_shared_q - z_block.reshape(-1, d)).square().sum(dim=-1),
        rtol=1e-4,
        atol=1e-6,
    )
    torch.testing.assert_close(
        measured["E_PBS"],
        (z_block_q.reshape(-1, d) - z_block.reshape(-1, d)).square().sum(dim=-1),
        rtol=1e-4,
        atol=1e-6,
    )


def test_zero_input_and_surrogate_invariant():
    d, b = 64, 8
    W = torch.randn(32, d)
    constants = precompute_distortion_constants(W, block_size=b)
    zeros = compute_distortion(torch.zeros(2, d), constants)
    for value in zeros.values():
        assert torch.isfinite(value).all()
        assert torch.equal(value, torch.zeros_like(value))

    torch.manual_seed(2)
    measured = compute_distortion(torch.randn(4, d), constants)
    assert (measured["D_PBS"] <= measured["D_PBR"] + 1e-5).all()


def test_chunking_does_not_change_results():
    torch.manual_seed(3)
    d, b = 64, 8
    x = torch.randn(8, d)
    constants = precompute_distortion_constants(torch.randn(32, d), block_size=b)
    first = compute_distortion(x, constants, chunk_size=1)
    second = compute_distortion(x, constants, chunk_size=8)
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
