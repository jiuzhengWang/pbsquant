"""Layer-norm fusion + Hadamard rotation pipeline.

Adapted from QuaRot's ``e2e/checkpoint_utils/rotation_utils.py``. The only
addition is ``tbs_block_size``: when set, the Hadamard folded into
``down_proj``'s input cols is the per-block Walsh–Hadamard of size
``tbs_block_size`` (= 128 for TBS-int) instead of the full
``intermediate_size`` Hadamard. Online, TBS-int's ``down_proj`` does the
matching block Hadamard before quantization.
"""

import gc
import math
import typing

import torch
import tqdm

from ..quarot.functional import (
    apply_exact_had_to_linear,
    is_pow2,
    random_hadamard_matrix,
)


def fuse_ln_linear(
    layernorm: torch.nn.Module,
    linear_layers: typing.Iterable[torch.nn.Linear],
) -> None:
    """Fold a LayerNorm's affine into the adjacent linear blocks."""
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype

        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)

        if hasattr(layernorm, "bias"):
            if linear.bias is None:
                linear.bias = torch.nn.Parameter(
                    torch.zeros(linear.out_features, dtype=torch.float64)
                )
            linear.bias.data = linear.bias.data.double() + torch.matmul(
                W_, layernorm.bias.double()
            )
            linear.bias.data = linear.bias.data.to(linear_dtype)


def fuse_layer_norms(model):
    """Fold all LayerNorms into adjacent linears, then mean-center embeddings."""
    # Untie lm_head and embed_tokens if they share storage, otherwise rotating
    # both sides would apply Q twice to the shared tensor.
    if (
        getattr(model.config, "tie_word_embeddings", False)
        or model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    ):
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.data.clone()
        )
        model.config.tie_word_embeddings = False

    # Embedding fusion
    W = model.model.embed_tokens
    W_ = W.weight.data.double()
    W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)

    layers = model.model.layers
    for layer in layers:
        fuse_ln_linear(
            layer.post_attention_layernorm,
            [layer.mlp.up_proj, layer.mlp.gate_proj],
        )
        fuse_ln_linear(
            layer.input_layernorm,
            [
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            ],
        )

    fuse_ln_linear(model.model.norm, [model.lm_head])


def rotate_embeddings(model, Q: torch.Tensor) -> None:
    W = model.model.embed_tokens
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_inputs(layer, Q) -> None:
    for W in [
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
    ]:
        dtype = W.weight.dtype
        W_ = W.weight.to(dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_output(layer, Q) -> None:
    W = layer.self_attn.o_proj
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_mlp_input(layer, Q):
    for W in [layer.mlp.up_proj, layer.mlp.gate_proj]:
        dtype = W.weight.dtype
        W_ = W.weight.data.to(dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_mlp_output(layer, Q, tbs_block_size: int | None = None):
    """Fold Q.T into down_proj output rows + a Hadamard into down_proj input cols.

    QuaRot path  (tbs_block_size=None):
        down_proj.W ← Q.T @ W @ H_full       — full Hadamard cancelled by
                                                 OnlineHadamard(intermediate_size)
                                                 in the runtime model.

    TBS-int path (tbs_block_size=128):
        down_proj.W ← Q.T @ W @ (I_n_blocks ⊗ H_block_size)
                                              — block Hadamard cancelled by
                                                 the block Hadamard inside
                                                 TbsIntDownProj.forward.
    """
    W = layer.mlp.down_proj
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)

    if tbs_block_size is None:
        # Full Hadamard along input dim (W's cols).
        apply_exact_had_to_linear(W, had_dim=-1, output=False)
    else:
        assert is_pow2(
            tbs_block_size
        ), f"tbs_block_size must be a power of 2, got {tbs_block_size}"
        assert W.in_features % tbs_block_size == 0, (
            f"in_features={W.in_features} must be a multiple of "
            f"tbs_block_size={tbs_block_size}"
        )
        # Block Hadamard along input dim. ``apply_exact_had_to_linear`` was
        # patched to support ``had_dim != -1, output=False`` for this path
        # (see e2e/quarot/functional/hadamard.py).
        apply_exact_had_to_linear(W, had_dim=tbs_block_size, output=False)

    if W.bias is not None:
        b = W.bias.data.to(dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_head(model, Q: torch.Tensor) -> None:
    W = model.lm_head
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_ov_proj(layer, head_num, head_dim):
    """Per-head Hadamard on V output (folded), full Hadamard on O input (folded).

    Online side (in modeling_llama.QuarotLlamaAttention):
        OnlineHadamard(num_heads) along the num_heads axis of attn_output.
    The combination cancels: H_full = H_num_heads ⊗ H_head_dim. Same fold
    is reused for the TBS-int path (TBS modifies ``down_proj`` only).
    """
    v_proj = layer.self_attn.v_proj
    o_proj = layer.self_attn.o_proj

    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)


@torch.inference_mode()
def rotate_model(model, tbs_block_size: int | None = None):
    """Apply Q (random Hadamard) to all weights and fold the online Hadamards.

    ``tbs_block_size`` controls the down_proj fold:
        None  → QuaRot   (full Hadamard, online OnlineHadamard(intermediate_size))
        128   → TBS-int  (block Hadamard, online block Hadamard inside
                          TbsIntDownProj)
    """
    Q = random_hadamard_matrix(model.config.hidden_size, model.device)
    config = model.config
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // num_heads

    rotate_embeddings(model, Q)
    rotate_head(model, Q)
    gc.collect()
    torch.cuda.empty_cache()

    layers = model.model.layers
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layer, Q)
        rotate_attention_output(layer, Q)
        rotate_mlp_input(layer, Q)
        rotate_mlp_output(layer, Q, tbs_block_size=tbs_block_size)
        rotate_ov_proj(layer, num_heads, head_dim)
