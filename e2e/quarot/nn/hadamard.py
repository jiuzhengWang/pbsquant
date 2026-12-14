import torch

from ..functional import get_hadK, matmul_hadU_cuda


class OnlineHadamard(torch.nn.Module):
    """Online Hadamard rotation along the last dim.

    Handles non-power-of-2 sizes via the K-decomposition (Walsh-Hadamard
    butterflies for the power-of-2 part, K-Hadamard for the residual).
    """

    def __init__(self, hadamard_dim: int, force_fp32: bool = False):
        super().__init__()
        self.fp32_had = force_fp32
        had_rem_dim, self.rem_dim = get_hadK(hadamard_dim)
        if had_rem_dim is not None:
            if not self.fp32_had:
                had_rem_dim = had_rem_dim.to(torch.float16)
            self.register_buffer("had_rem_dim", had_rem_dim)
        else:
            self.had_rem_dim = None

    def forward(self, x):
        x_dtype = x.dtype
        if self.fp32_had:
            x = x.float()
        x = matmul_hadU_cuda(x, self.had_rem_dim, self.rem_dim)
        return x.to(x_dtype)
