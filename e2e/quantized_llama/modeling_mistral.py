"""Quantized Mistral — mirrors ``modeling_llama.py`` but inherits from
``transformers.MistralForCausalLM``.

Mistral and Llama share an essentially identical SDPA-based decoder layer
in modern transformers (≥ 4.42), so the QuarotLlamaAttention/MLP code
ports over with just class-name swaps. We keep this as a sibling module
to make the architectural separation explicit at load time.

The runtime contract is the same as QuarotLlamaForCausalLM:
   * config.quant_method ∈ {"quarot", "tbs"} routes ``down_proj``
   * KV cache stays FP16
   * Attention backend defaults to ``sdpa`` / ``eager``
"""

from typing import Callable, Optional

import torch
import torch.nn as nn
from transformers import MistralConfig
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.mistral.modeling_mistral import (
    MistralAttention,
    MistralForCausalLM,
    MistralMLP,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

from .. import quarot
from ..tbs.nn import TbsIntDownProj


ALL_LAYERNORM_LAYERS.append(quarot.nn.RMSNorm)


# ─── Config ────────────────────────────────────────────────────────────────


class QuarotMistralConfig(MistralConfig):
    model_type = "mistral_quarot"

    def __init__(self, quant_method: str = "quarot", **kwargs):
        super().__init__(**kwargs)
        self.quant_method = quant_method


# ─── Quantized Attention ──────────────────────────────────────────────────


class QuarotMistralAttention(MistralAttention):
    """Q/K/V/O become Linear4bit; one shared Quantizer for q/k/v.

    Online head-mixing Hadamard on attn_output, same as the Llama variant
    (head_dim H is folded into V/O at checkpoint build).
    """

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.quantizer = quarot.nn.Quantizer()
        self.q_proj = quarot.nn.Linear4bit.from_float(self.q_proj)
        self.k_proj = quarot.nn.Linear4bit.from_float(self.k_proj)
        self.v_proj = quarot.nn.Linear4bit.from_float(self.v_proj)
        self.o_proj_hadamard = quarot.nn.OnlineHadamard(config.num_attention_heads)
        self.o_proj = nn.Sequential(
            quarot.nn.Quantizer(),
            quarot.nn.Linear4bit.from_float(self.o_proj),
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
            sliding_window=getattr(self.config, "sliding_window", None),
            **kwargs,
        )

        attn_output = self.o_proj_hadamard(attn_output.transpose(-1, -2)).transpose(
            -1, -2
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


# ─── Quantized MLP ────────────────────────────────────────────────────────


class QuarotMistralMLP(MistralMLP):
    def __init__(self, config):
        super().__init__(config)
        self.quantizer = quarot.nn.Quantizer()
        self.up_proj = quarot.nn.Linear4bit.from_float(self.up_proj)
        self.gate_proj = quarot.nn.Linear4bit.from_float(self.gate_proj)

        method = getattr(config, "quant_method", "quarot")
        if method == "tbs":
            self.down_proj = TbsIntDownProj(
                in_features=self.intermediate_size,
                out_features=self.hidden_size,
                bias=False,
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
        x = self.quantizer(x)
        return super().forward(x)


# ─── Top-level model ──────────────────────────────────────────────────────


class QuarotMistralForCausalLM(MistralForCausalLM):
    """MistralForCausalLM with quantized attn + MLP and weight-less RMSNorm."""

    config_class = QuarotMistralConfig

    def __init__(self, config):
        super().__init__(config)
        self.model.norm = quarot.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        for layer_idx, layer in enumerate(self.model.layers):
            layer.self_attn = QuarotMistralAttention(config=config, layer_idx=layer_idx)
            layer.input_layernorm = quarot.nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            layer.post_attention_layernorm = quarot.nn.RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            layer.mlp = QuarotMistralMLP(config=config)
