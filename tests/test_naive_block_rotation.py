import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))

import hadamard_utils
import quant_utils


def test_identity_block_rotation_per_token_matches_reference():
    torch.manual_seed(2)
    hidden_size = 16
    block_size = 4
    weight = torch.randn(8, hidden_size)
    bias = torch.randn(8)
    module = torch.nn.Linear(hidden_size, 8, bias=True)
    with torch.no_grad():
        module.weight.copy_(weight)
        module.bias.copy_(bias)
    wrapper = quant_utils.ActQuantWrapper(module)
    wrapper.use_perm_block_rotation = True
    wrapper.block_size = block_size
    wrapper.quantizer.configure(bits=4, groupsize=-1, sym=True)
    x = torch.randn(2, 3, hidden_size)
    x[0, 0, :block_size] = 0

    rotated = hadamard_utils.hadamard_transform_safe(
        x.reshape(-1, hidden_size // block_size, block_size),
        scale=1 / (block_size**0.5),
    ).reshape_as(x)
    flat = rotated.reshape(-1, hidden_size)
    scales = flat.abs().amax(dim=-1, keepdim=True) / 7
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    integers = torch.clamp(torch.round(flat / scales), -8, 7)
    dequantized = (integers * scales).reshape_as(rotated)
    expected = torch.nn.functional.linear(dequantized, weight, bias)

    actual = wrapper(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
