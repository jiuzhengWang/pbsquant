"""Regression test: permutation calibration must preserve the model's exact
function when capturing down_proj activations (matching the o_proj online
rotation path used during inference).
"""

import argparse
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (fast Hadamard)")


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=2, vocab_size=512, max_position_embeddings=128, tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("calib_block", [None, 64])
def test_calibration_model_matches_original(calib_block):
    import permutation_utils
    import quant_utils
    import rotation_utils

    ref = _tiny_llama()
    # Reference = layernorm-fused model. (fuse_layer_norms itself is not exactly
    # function-preserving on a randomly initialised tiny model because RMSN's eps
    # dominates its tiny activations; the rotation + online wrappers must be.)
    rotation_utils.fuse_layer_norms(ref)
    model = copy.deepcopy(ref)
    ns = argparse.Namespace(rotate_mode="hadamard", tbs=calib_block is not None,
                            tbs_block_size=calib_block or -1, permute=False,
                            optimized_rotation_path=None)
    rotation_utils.rotate_model(model, ns)
    quant_utils.add_actquant(model)
    permutation_utils.configure_calibration_wrappers(model, calib_block)

    x = torch.randint(0, 512, (2, 64))
    with torch.no_grad():
        a = ref.cuda()(x.cuda()).logits.float()
        b = model.cuda()(x.cuda()).logits.float()
    rel = (a - b).norm() / a.norm()
    assert rel < 1e-3, f"calibration model is not function-preserving: rel err {rel:.3e}"
