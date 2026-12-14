"""Quantized Llama for the e2e pipeline.

Adapted from QuaRot's ``e2e/quantized_llama/modeling_llama.py`` for
transformers 4.57's unified attention API. Supports two methods via
``config.quant_method``:

  * ``"quarot"`` — QuaRot's path: full Hadamard online before down_proj,
                   per-token INT4 input, INT4 GEMM via ``e2e.quarot._CUDA``.
  * ``"tbs"``    — TBS-int: block Hadamard (block_size=128) online inside
                   ``down_proj``, per-(token, block) INT4 + INT16 ratio,
                   GEMM via ``tbsgemm_ops.tbsgemm_w4a4_blockint``.

Everything else (q/k/v/o_proj quantization, layernorm fusion + RMSNorm
swap, head-wise V/O Hadamard) is shared between the two methods.

KV cache stays FP16 — we skip QuaRot's INT4 paged KV cache to keep the
port simple (see e2e/README.md).
"""

from typing import Callable, Optional

import torch
import torch.nn as nn
from transformers import LlamaConfig
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    LlamaMLP,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

from .. import quarot
from ..tbs.nn import TbsIntDownProj


# Make sure HF treats our weight-less RMSNorm like a layernorm for
# device dispatch / serialization.
ALL_LAYERNORM_LAYERS.append(quarot.nn.RMSNorm)


def _linear4bit_cls_for(config):
    """Pick the Linear4bit implementation for q/k/v/o/up/gate (NOT down_proj).

    Both methods use ``quarot.nn.Linear4bit`` here. The TBS-int method *only*
    differs from QuaRot in ``down_proj``:
        QuaRot:  Sequential(OnlineHadamard(intermediate_size),
                            Quantizer, Linear4bit)
        TBS:     TbsIntDownProj(in=intermediate_size, out=hidden_size)
    """
    return quarot.nn.Linear4bit


# ─── Config ────────────────────────────────────────────────────────────────


class QuarotLlamaConfig(LlamaConfig):
    """Config carrying the quantization method.

    ``quant_method`` is "quarot" or "tbs". Stored as ``model_type`` "llama_quarot"
    so that AutoConfig routes through this class.
    """

    model_type = "llama_quarot"

    def __init__(self, quant_method: str = "quarot", **kwargs):
        super().__init__(**kwargs)
        self.quant_method = quant_method


# ─── Quantized Attention ──────────────────────────────────────────────────


class QuarotLlamaAttention(LlamaAttention):
    """Q/K/V/O projections become Linear4bit; one shared Quantizer for q/k/v.

    Online head-mixing Hadamard is applied to ``attn_output`` along the
    num_heads axis (the head_dim part is folded into V/O at checkpoint
    build, see ``rotate_ov_proj``).
    """

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.quantizer = quarot.nn.Quantizer()
        Linear4bitCls = _linear4bit_cls_for(config)
        self.q_proj = Linear4bitCls.from_float(self.q_proj)
        self.k_proj = Linear4bitCls.from_float(self.k_proj)
        self.v_proj = Linear4bitCls.from_float(self.v_proj)
        self.o_proj_hadamard = quarot.nn.OnlineHadamard(config.num_attention_heads)
        self.o_proj = nn.Sequential(
            quarot.nn.Quantizer(),
            Linear4bitCls.from_float(self.o_proj),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # Shared quantization for q/k/v.
        x_q = self.quantizer(hidden_states)
        query_states = self.q_proj(x_q).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(x_q).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(x_q).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[
                self.config._attn_implementation
            ]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        # attn_output shape: (bsz, q_len, num_heads, head_dim).
        # Apply num_heads Hadamard online (the head_dim Hadamard is folded
        # into V output and O input by rotate_ov_proj).
        attn_output = self.o_proj_hadamard(attn_output.transpose(-1, -2)).transpose(
            -1, -2
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ─── Quantized MLP (both methods) ─────────────────────────────────────────


class QuarotLlamaMLP(LlamaMLP):
    """W4A4 MLP. Up/gate use the QuaRot Linear4bit path. ``down_proj`` is:

      * QuaRot:  Sequential(OnlineHadamard(intermediate_size), Quantizer, Linear4bit)
      * TBS-int: TbsIntDownProj(intermediate_size, hidden_size, bias=...)

    The shared input-quantizer (``self.quantizer``) lets up/gate share one
    quantization (matches QuaRot's source).
    """

    def __init__(self, config):
        super().__init__(config)
        self.quantizer = quarot.nn.Quantizer()
        Linear4bitCls = _linear4bit_cls_for(config)
        self.up_proj = Linear4bitCls.from_float(self.up_proj)
        self.gate_proj = Linear4bitCls.from_float(self.gate_proj)

        method = getattr(config, "quant_method", "quarot")
        if method == "tbs":
            self.down_proj = TbsIntDownProj(
                in_features=self.intermediate_size,
                out_features=self.hidden_size,
                bias=getattr(config, "mlp_bias", False),
            )
        elif method == "quarot":
            self.down_proj = nn.Sequential(
                quarot.nn.OnlineHadamard(self.intermediate_size),
                quarot.nn.Quantizer(),
                quarot.nn.Linear4bit.from_float(self.down_proj),
            )
        else:
            raise ValueError(
                f"Unknown quant_method={method!r} (expected 'quarot' or 'tbs')"
            )

    def forward(self, x):
        # Quantize once for up/gate; LlamaMLP.forward handles the rest.
        x = self.quantizer(x)
        return super().forward(x)


# ─── Top-level model ──────────────────────────────────────────────────────


class QuarotLlamaForCausalLM(LlamaForCausalLM):
    """LlamaForCausalLM with quantized attention + MLP and weight-less RMSNorm.

    Selects the down_proj path via ``config.quant_method``. Attention is
    shared between methods (TBS-int only modifies down_proj).
    """

    config_class = QuarotLlamaConfig

    def __init__(self, config):
        super().__init__(config)
        # Pre-head norm (model.norm) becomes weight-less.
        self.model.norm = quarot.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        for layer_idx, layer in enumerate(self.model.layers):
            layer.self_attn = QuarotLlamaAttention(config=config, layer_idx=layer_idx)
            layer.input_layernorm = quarot.nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            layer.post_attention_layernorm = quarot.nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            layer.mlp = QuarotLlamaMLP(config=config)
