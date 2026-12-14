import torch


class RMSNorm(torch.nn.Module):
    """Weight-less RMS normalization.

    QuaRot's ``fuse_layer_norms`` folds each LayerNorm's weight into the
    next linear layer, so the runtime norm is just RMS without an
    elementwise scale.
    """

    def __init__(self, mean_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.mean_dim = mean_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if x.dtype == torch.float16:
            x = x.to(torch.float32)
        variance = x.pow(2).sum(-1, keepdim=True) / self.mean_dim
        x = x * torch.rsqrt(variance + self.eps)
        return x.to(input_dtype)
