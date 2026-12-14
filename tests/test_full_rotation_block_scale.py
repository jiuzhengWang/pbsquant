import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))

import hadamard_utils
import quant_utils


def _make_wrapper(weight, bias, groupsize):
    module = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=True)
    with torch.no_grad():
        module.weight.copy_(weight)
        module.bias.copy_(bias)
    wrapper = quant_utils.ActQuantWrapper(module)
    had_k, k = hadamard_utils.get_hadK(weight.shape[1])
    wrapper.online_full_had = True
    wrapper.had_K = had_k
    wrapper.K = k
    wrapper.quantizer.configure(bits=4, groupsize=groupsize, sym=True)
    return wrapper


def test_full_rotation_then_per_block_scale_matches_reference():
    torch.manual_seed(0)
    hidden_size = 16
    block_size = 4
    weight = torch.randn(8, hidden_size)
    bias = torch.randn(8)
    x = torch.randn(2, 3, hidden_size)
    x[0, 0, :block_size] = 0
    wrapper = _make_wrapper(weight, bias, block_size)

    had_k, k = hadamard_utils.get_hadK(hidden_size)
    rotated = hadamard_utils.matmul_hadU_cuda(x, had_k, k)
    blocks = rotated.reshape(*x.shape[:-1], hidden_size // block_size, block_size)
    scales = blocks.abs().amax(dim=-1, keepdim=True) / 7
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    integers = torch.clamp(torch.round(blocks / scales), -8, 7)
    dequantized = (integers * scales).reshape_as(rotated)
    expected = torch.nn.functional.linear(dequantized, weight, bias)

    actual = wrapper(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


def test_full_vector_group_matches_existing_per_token_path():
    torch.manual_seed(1)
    hidden_size = 16
    weight = torch.randn(8, hidden_size)
    bias = torch.randn(8)
    x = torch.randn(2, 3, hidden_size)
    per_token = _make_wrapper(weight, bias, -1)
    full_vector_group = _make_wrapper(weight, bias, hidden_size)

    expected = per_token(x)
    actual = full_vector_group(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
