"""Streaming-statistics permutation algorithms == original full-activation versions."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))
import permutation_utils as P  # noqa: E402


def _ref_massdiff(x, block_size):
    """Original implementation (materialises the per-token block norms)."""
    x = x.to(torch.float64)
    scores = torch.abs(x).mean(dim=0)
    _, indexes = torch.sort(scores, descending=True)
    num_blocks = x.shape[-1] // block_size
    block_norm = torch.stack([torch.abs(x[:, indexes[k]]) for k in range(num_blocks)], dim=1)
    block_idxs = [[int(indexes[k].item())] for k in range(num_blocks)]
    for i in indexes[num_blocks:]:
        col = torch.abs(x[:, i])
        norms_after = (block_norm + col.unsqueeze(1)).mean(dim=0)
        min_block = int(torch.argmin(norms_after).item())
        block_norm[:, min_block] += col
        block_idxs[min_block].append(int(i.item()))
        if len(block_idxs[min_block]) == block_size:
            block_norm[:, min_block] = float("inf")
    return torch.tensor([j for blk in block_idxs for j in blk])


def _ref_zigzag(x, block_size):
    _, sorted_idx = torch.sort(torch.abs(x).amax(dim=0), descending=True)
    return P._zigzag_indices(sorted_idx, block_size)


def _data(seed, n=512, d=1024):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    x[:, torch.randperm(d, generator=g)[:16]] *= 50  # heavy-tailed outlier channels
    return x


def test_massdiff_matches_reference():
    for seed in range(3):
        x = _data(seed)
        for b in (32, 128):
            ref = _ref_massdiff(x, b)
            # streaming over chunks of tokens must give the same permutation
            st = P.ChannelStats()
            for chunk in x.split(100):
                st.update(chunk)
            got = P.perm_massdiff(st, b)
            assert torch.equal(ref, got), (seed, b)
            assert torch.equal(torch.sort(got).values, torch.arange(x.shape[1]))


def test_zigzag_matches_reference():
    for seed in range(3):
        x = _data(seed)
        st = P.ChannelStats()
        for chunk in x.split(77):
            st.update(chunk)
        for b in (32, 128):
            assert torch.equal(_ref_zigzag(x, b), P.perm_zigzag(st, b))
