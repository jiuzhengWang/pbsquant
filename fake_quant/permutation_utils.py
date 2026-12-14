"""
Calibrated channel permutation for the down_proj input region (R4).

Implements two families of permutations and folds them offline into MLP weights:
- zigzag      : DuQuant (Lin et al., NeurIPS 2024) - sort channels by absmax desc, zigzag across blocks
- massdiff    : MixQuant (Sanjeet, Colbert et al., 2026)   - greedy mass diffusion to balance per-block L1
- absmax      : sort by absmax desc only (baseline)
- random      : random shuffle (ablation)

The MLP region SiLU(gate(x)) * up(x) -> down(...) is permutation-equivariant in the
intermediate_size dimension (elementwise SiLU + elementwise mul + linear). So a
permutation P over intermediate_size can be absorbed into:
    up_proj.weight   <- up_proj.weight[P, :]
    gate_proj.weight <- gate_proj.weight[P, :]
    down_proj.weight <- down_proj.weight[:, P]
    (biases on up/gate also get permuted along output dim)
This leaves the function invariant and incurs zero online cost; the block Hadamard
applied online at down_proj input then sees mass-balanced blocks.
"""

import logging
import os

import torch
from tqdm import tqdm

import hadamard_utils
import model_utils
import quant_utils


# ============================================================================
# Permutation algorithms
# ============================================================================


class ChannelStats:
    """Streaming per-channel statistics of the down_proj input.

    Every permutation algorithm here only needs per-channel max|x| (zigzag,
    absmax) and per-channel mean|x| (MassDiff: the expected post-add block L1
    norm, mean_t sum_{c in block} |x_tc|, is linear in the per-channel means), so
    we accumulate them token-by-token instead of materialising the full
    (N_tokens x D) activation matrix (~70-90 GB for 7-8B models at 128x2048).
    """

    def __init__(self):
        self.abs_sum = None  # float64 [D]
        self.abs_max = None  # float32 [D]
        self.n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).abs()
        s = x.sum(dim=0, dtype=torch.float64)
        m = x.amax(dim=0).float()
        if self.abs_sum is None:
            self.abs_sum, self.abs_max = s, m
        else:
            self.abs_sum += s
            self.abs_max = torch.maximum(self.abs_max, m)
        self.n += x.shape[0]

    @property
    def abs_mean(self) -> torch.Tensor:
        return self.abs_sum / self.n

    @property
    def dim(self) -> int:
        return self.abs_sum.shape[0]

    @classmethod
    def from_tensor(cls, x: torch.Tensor) -> "ChannelStats":
        st = cls()
        st.update(x)
        return st


def _stats(x) -> ChannelStats:
    return x if isinstance(x, ChannelStats) else ChannelStats.from_tensor(x)


def _zigzag_indices(sorted_idx: torch.Tensor, block_size: int) -> torch.Tensor:
    """Distribute the absmax-sorted channels across blocks in a back-and-forth pattern.

    Following brevitas's compact form (which matches DuQuant Sec 3.2 description):
    reshape sorted indices to (block_size, num_blocks), flip every other row, then
    transpose+flatten so block 1 receives ranks 1, 2K, 2K+1, ... and so on.
    """
    indexes = sorted_idx.view(block_size, sorted_idx.shape[-1] // block_size)
    indexes[1::2] = torch.flip(indexes[1::2], dims=[1])
    return indexes.t().contiguous().flatten()


def perm_zigzag(x, block_size: int) -> torch.Tensor:
    """DuQuant (Lin et al. 2024) zigzag permutation. x: (N, D) tensor or ChannelStats."""
    st = _stats(x)
    if st.dim == block_size:
        return torch.arange(block_size)
    _, sorted_idx = torch.sort(st.abs_max.cpu(), descending=True)
    return _zigzag_indices(sorted_idx, block_size)


def perm_random(x, block_size: int) -> torch.Tensor:
    """Random shuffle (ablation baseline)."""
    return torch.randperm(_stats(x).dim)


def perm_absmax(x, block_size: int) -> torch.Tensor:
    """Sort by absmax descending (no zigzag, no balancing). Naive baseline."""
    _, sorted_idx = torch.sort(_stats(x).abs_max.cpu(), descending=True)
    return sorted_idx


def perm_massdiff(x, block_size: int) -> torch.Tensor:
    """MixQuant (Sanjeet, Colbert et al. 2026) Algorithm 1: greedy mass diffusion.

    Sorts channels by mean |x| desc, then assigns each channel to the block whose
    expected post-add per-block L1 norm is smallest. Empties full blocks.
    Expected block norm = sum of the member channels' mean |x| (linearity of the
    token mean), so only per-channel means are needed.
    """
    st = _stats(x)
    if st.dim == block_size:
        return torch.arange(block_size)
    scores = st.abs_mean.cpu().double()
    _, indexes = torch.sort(scores, descending=True)
    num_blocks = st.dim // block_size

    # Seed each block with its own initial channel (the top num_blocks by mean|x|).
    block_norm = scores[indexes[:num_blocks]].clone()
    block_idxs = [[int(indexes[k])] for k in range(num_blocks)]
    for i in indexes[num_blocks:].tolist():
        min_block = int(torch.argmin(block_norm + scores[i]))
        block_norm[min_block] += scores[i]
        block_idxs[min_block].append(i)
        if len(block_idxs[min_block]) == block_size:
            block_norm[min_block] = float("inf")

    flat = [j for blk in block_idxs for j in blk]
    return torch.tensor(flat, dtype=torch.long)


PERM_FN = {
    "zigzag": perm_zigzag,
    "massdiff": perm_massdiff,
    "absmax": perm_absmax,
    "random": perm_random,
}


# ============================================================================
# Calibration: streaming layer-by-layer to avoid holding all activations at once
# ============================================================================


@torch.no_grad()
def configure_calibration_wrappers(
    model, calib_block=None, optimized_rotation_path=None
):
    """Function-preserving online rotations for the (unquantized) calibration
    forward; mirrors main.py. See the comment in calibrate()."""
    qlayers = quant_utils.find_qlayers(model)
    head_dim_local = model_utils.get_head_dim(model.config)
    for name in qlayers:
        wrapper = qlayers[name]
        if not isinstance(wrapper, quant_utils.ActQuantWrapper):
            continue
        if "down_proj" in name:
            if calib_block:
                wrapper.use_perm_block_rotation = True
                wrapper.block_size = calib_block
            else:
                had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
                wrapper.online_full_had = True
                wrapper.had_K = had_K
                wrapper.K = K
        elif "o_proj" in name:
            if optimized_rotation_path:
                wrapper.online_partial_had = False
            else:
                wrapper.online_partial_had = True
                wrapper.had_dim = head_dim_local
                had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
                wrapper.had_K = had_K
                wrapper.K = K


@torch.no_grad()
def calibrate(model, dataloader, dev, args):
    """Run forward through the model layer-by-layer; capture down_proj inputs;
    compute the chosen permutation for each layer.

    Returns (permutations: dict[str, dict[int, LongTensor]], block_size: int)
    keyed by algorithm name. All algorithms in PERM_FN are computed on the same
    captured activations - the expensive part (model forward) runs only once.
    """
    # ---- block size ----
    if args.permute_block_size > 0:
        block_size = args.permute_block_size
    else:
        block_size = model_utils.get_head_dim(model.config)
    assert model.config.intermediate_size % block_size == 0, (
        f"intermediate_size {model.config.intermediate_size} not divisible by "
        f"block_size {block_size}"
    )

    # ---- mirror gptq_fwrd: catch the first layer's input ----
    use_cache = model.config.use_cache
    model.config.use_cache = False
    # NOTE: use get_layers (returns the live nn.ModuleList) NOT get_transformer_layers
    # (returns a list comprehension, so mutations don't propagate to the model).
    layers = model_utils.get_layers(model)

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    if hasattr(model.model, "norm") and model.model.norm is not None:
        model.model.norm = model.model.norm.to(dev)
    if hasattr(model.model, "rotary_emb") and model.model.rotary_emb is not None:
        # transformers >= 4.43 hoists rotary_emb to LlamaModel; LlamaModel.forward
        # invokes it once before the layer loop, so when the rest of the model
        # stays on cpu it has to be co-located with the input on dev.
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    layers[0] = layers[0].to(dev)

    nsamples = args.permute_nsamples
    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None, "position_ids": None}

    class Catcher(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.module = mod
            self.attention_type = getattr(mod, "attention_type", None)

        def forward(self, inp, **kw):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kw.get("attention_mask")
            cache["position_ids"] = kw.get("position_ids")
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        if cache["i"] >= nsamples:
            break
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module.cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    if hasattr(model.model, "norm") and model.model.norm is not None:
        model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    attention_mask = cache["attention_mask"]
    position_ids = cache["position_ids"]
    position_embeddings = model_utils.get_position_embeddings(
        model, inps[0:1], position_ids
    )
    if hasattr(model.model, "rotary_emb") and model.model.rotary_emb is not None:
        model.model.rotary_emb = model.model.rotary_emb.cpu()

    # Configure online rotations on the ActQuantWrapper-wrapped down_proj/o_proj
    # so the layer-by-layer forward is function-preserving (no quantization here).
    # Mirrors main.py:
    #   * o_proj: online cross-head Hadamard (H_{n_h} ⊗ I_{d_h}) unless SpinQuant
    #     R2 (--optimized_rotation_path) is active.
    #   * down_proj: full Hadamard when supported, else block Hadamard.
    configure_calibration_wrappers(
        model,
        getattr(args, "calib_rotation_block_size", None),
        getattr(args, "optimized_rotation_path", None),
    )

    # ---- per-layer pass: hook down_proj input, compute perm for ALL fns ----
    outs = torch.zeros_like(inps)
    permutations = {fn_name: {} for fn_name in PERM_FN}

    for i in tqdm(range(len(layers)), desc="[permute calib] layers"):
        layer = layers[i].to(dev)

        # mlp.down_proj might be either nn.Linear or ActQuantWrapper depending on
        # whether add_actquant has been called. forward_pre_hook works for both.
        sink = layer.mlp.down_proj
        stats = ChannelStats()

        def hook(_m, inp):
            stats.update(inp[0].detach())

        h = sink.register_forward_pre_hook(hook)

        for j in range(nsamples):
            kw = {"attention_mask": attention_mask, "position_ids": position_ids}
            if position_embeddings is not None:
                kw["position_embeddings"] = position_embeddings
            outs[j] = layer(inps[j].unsqueeze(0), **kw)[0]

        h.remove()

        if stats.n:
            # Every algorithm uses the same per-channel statistics.
            for fn_name, fn in PERM_FN.items():
                permutations[fn_name][i] = fn(stats, block_size).cpu().contiguous()
            del stats
            torch.cuda.empty_cache()

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.config.use_cache = use_cache
    return permutations, block_size


# ============================================================================
# Folding: absorb a permutation into surrounding linear-layer weights
# ============================================================================


@torch.no_grad()
def fold_perm_into_mlp(layer, perm: torch.Tensor) -> None:
    """In-place: permute up/gate output rows and down input columns by `perm`.

    Only valid when the MLP has the standard SiLU(gate) * up shape (LLaMA/Qwen2/Qwen3).
    """
    assert (
        hasattr(layer, "mlp")
        and hasattr(layer.mlp, "down_proj")
        and hasattr(layer.mlp, "up_proj")
        and hasattr(layer.mlp, "gate_proj")
    ), (
        "fold_perm_into_mlp only supports gated MLPs (up/gate/down). OPT-style "
        "fc1/fc2 MLPs are not supported."
    )

    def _wt(m):
        # Linear or ActQuantWrapper(Linear) - in either case .weight points at the data
        return m.weight

    def _bias(m):
        return m.bias if hasattr(m, "bias") else None

    p_up = perm.to(_wt(layer.mlp.up_proj).device).long()
    p_gate = perm.to(_wt(layer.mlp.gate_proj).device).long()
    p_down = perm.to(_wt(layer.mlp.down_proj).device).long()

    _wt(layer.mlp.up_proj).data = _wt(layer.mlp.up_proj).data[p_up, :].contiguous()
    _wt(layer.mlp.gate_proj).data = (
        _wt(layer.mlp.gate_proj).data[p_gate, :].contiguous()
    )
    _wt(layer.mlp.down_proj).data = (
        _wt(layer.mlp.down_proj).data[:, p_down].contiguous()
    )

    b = _bias(layer.mlp.up_proj)
    if b is not None:
        b.data = b.data[p_up].contiguous()
    b = _bias(layer.mlp.gate_proj)
    if b is not None:
        b.data = b.data[p_gate].contiguous()


@torch.no_grad()
def apply_permutations(model, permutations) -> None:
    """Fold every layer's permutation into its MLP weights (in-place)."""
    layers = model_utils.get_layers(model)
    n = 0
    for idx, layer in enumerate(layers):
        if idx not in permutations:
            continue
        fold_perm_into_mlp(layer, permutations[idx])
        n += 1
    logging.info(f"Folded permutations into {n} MLP regions.")


# ============================================================================
# Cache I/O
# ============================================================================


def default_cache_path(model_name: str, block_size: int, save_dir: str = None) -> str:
    if save_dir is None:
        save_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "permutation_cache"
        )
    safe = model_name.replace("/", "_").lstrip("_")
    return os.path.join(save_dir, f"{safe}_b{block_size}.pt")


def save(path: str, permutations, meta: dict) -> None:
    """Save a multi-fn permutation cache.

    permutations: dict[str, dict[int, LongTensor]] keyed by algorithm name.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "meta": meta,
        "permutations": {
            fn_name: {int(k): v.cpu() for k, v in p.items()}
            for fn_name, p in permutations.items()
        },
    }
    torch.save(payload, path)
    n_layers = len(next(iter(permutations.values()))) if permutations else 0
    logging.info(
        f"Saved {n_layers} layer permutations across {len(permutations)} "
        f"algorithms ({sorted(permutations.keys())}) to {path}"
    )


def load(path: str):
    """Load a multi-fn permutation cache.

    Returns (meta, permutations) where permutations is dict[str, dict[int, Tensor]].
    """
    payload = torch.load(path, map_location="cpu")
    return payload["meta"], {
        fn_name: {int(k): v for k, v in p.items()}
        for fn_name, p in payload["permutations"].items()
    }
