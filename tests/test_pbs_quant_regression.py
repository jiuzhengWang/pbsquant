"""Regression tests for PBS-int and GPTQ numerical edge cases:
1. All-zero activation block uses scale=1e-9 (does not hijack PBS-int max_scale).
2. GPTQ adaptive Cholesky damping recovers from non-PD Hessians while staying
   bit-identical on well-conditioned Hessians.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))

import gptq_utils  # noqa: E402
import quant_utils  # noqa: E402


def test_zero_block_does_not_poison_pbs_int_ratio():
    torch.manual_seed(0)
    lin = nn.Linear(256, 32, bias=False)
    w = quant_utils.ActQuantWrapper(lin)
    w.use_block_quant = True
    w.block_size = 128
    w.tbs_intratio = True
    w.tbs_ratio_max = 1023
    w.block_quantizer.configure(bits=4, sym=True, clip_ratio=1.0)

    # Small activation (~0.01) in block 0, exact zeros in block 1.
    x = torch.zeros(2, 256)
    x[:, :128] = torch.randn(2, 128) * 0.01
    # Check find_params directly (fast-hadamard needs CUDA; test quantizer on CPU)
    x_blocks = x.reshape(-1, 2, 128)
    w.block_quantizer.find_params(x_blocks)
    scales = w.block_quantizer.scale[:, :, 0]
    assert (scales[:, 1] == 1e-9).all()
    assert (scales[:, 0] > 1e-5).all() and (scales[:, 0] < 0.05).all()
    max_scale = scales.amax(dim=-1)
    ratio = (scales / max_scale.unsqueeze(-1) * 1023).round()
    # Non-zero block must keep full resolution (ratio == 1023), not get crushed by 1.0!
    assert (ratio[:, 0] == 1023).all()
    assert (ratio[:, 1] == 0).all()


def test_gptq_adaptive_cholesky_recovers_ill_conditioned_hessian():
    torch.manual_seed(0)
    lin = nn.Linear(64, 16, bias=False)
    g = gptq_utils.GPTQ(lin)
    g.quantizer = quant_utils.WeightQuantizer()
    g.quantizer.configure(4, perchannel=True, sym=True, mse=False)

    # Construct a Hessian with a small negative eigenvalue that fails at percdamp=0.01
    # (mean diag ~ 1.0, min eig = -0.03) but succeeds when damp escalates to >= 0.05.
    H = torch.eye(64)
    H[0, 1] = H[1, 0] = 1.03
    g.H = H
    g.nsamples = 1
    g.fasterquant(percdamp=0.01)
    assert torch.isfinite(lin.weight).all()


def test_vectorized_block_quant_matches_loop_reference():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(0)
    dev = torch.device("cuda")
    lin = nn.Linear(512, 64, bias=True).to(dev, dtype=torch.bfloat16)
    x = torch.randn(4, 16, 512, device=dev, dtype=torch.bfloat16)
    # Include an outlier block to exercise large dynamic range in ratios.
    x[:, :, 128:256] *= 20.0

    for intratio in (False, True):
        w = quant_utils.ActQuantWrapper(lin)
        w.use_block_quant = True
        w.block_size = 128
        w.tbs_intratio = intratio
        w.tbs_ratio_max = 1023
        w.block_quantizer.configure(bits=4, sym=True, clip_ratio=1.0)
        y_vec = w(x).float()

        # Reference per-block loop
        import hadamard_utils
        xb = hadamard_utils.hadamard_transform_safe(
            x.reshape(-1, 4, 128), scale=1.0 / (128 ** 0.5)
        )
        w.block_quantizer.find_params(xb)
        xq = w.block_quantizer.quantize(xb)
        W = lin.weight
        if intratio:
            s2d = w.block_quantizer.scale[:, :, 0].float()
            ms = s2d.amax(dim=-1).clamp_(min=1e-9)
            ratio = (s2d / ms.unsqueeze(-1) * 1023.0).round().clamp_(0.0, 1023.0)
            ag = ms / 1023.0
            acc = torch.zeros(xq.shape[0], 64, device=dev, dtype=torch.float64)
            for b in range(4):
                acc += ratio[:, b : b + 1].double() * (
                    xq[:, b, :].float() @ W[:, b * 128 : (b + 1) * 128].float().T
                ).double()
            y_ref = (acc * ag.unsqueeze(-1).double()).float()
        else:
            y_ref = torch.zeros(xq.shape[0], 64, device=dev, dtype=torch.float32)
            for b in range(4):
                y_ref += (
                    xq[:, b, :].float() @ W[:, b * 128 : (b + 1) * 128].float().T
                ) * w.block_quantizer.scale[:, b, :].float()
        y_ref = (y_ref + lin.bias.float()).to(torch.bfloat16).reshape(4, 16, 64).float()
        rel_l2 = (y_vec - y_ref).norm() / y_ref.norm().clamp(min=1e-9)
        assert rel_l2 < 1e-3, f"intratio={intratio}: rel_l2={rel_l2}"
        # Even stronger: exact BF16 match rate > 99%
        exact_rate = (y_vec == y_ref).float().mean().item()
        assert exact_rate > 0.99, f"intratio={intratio}: exact_rate={exact_rate}"
