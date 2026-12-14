import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fake_quant"))

import gptq_utils
import hadamard_utils
import model_utils
import permutation_utils
import quant_utils
import rotation_utils


@pytest.fixture(autouse=True)
def _restore_torch_initializers():
    names = ("kaiming_uniform_", "uniform_", "normal_")
    original = {name: getattr(torch.nn.init, name) for name in names}
    yield
    for name, function in original.items():
        setattr(torch.nn.init, name, function)


def _tiny_qwen3(
    head_dim=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=512,
    attention_bias=False,
):
    torch.manual_seed(7)
    config = transformers.Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=128,
        rms_norm_eps=3e-6,
        attention_bias=attention_bias,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        use_cache=False,
    )
    model = transformers.Qwen3ForCausalLM(config)
    model.set_attn_implementation("eager")
    model.eval()
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, 64))
        for layer in model.model.layers:
            layer.input_layernorm.weight.copy_(torch.linspace(0.75, 1.25, 64))
            layer.post_attention_layernorm.weight.copy_(torch.linspace(1.25, 0.75, 64))
            layer.self_attn.q_norm.weight.copy_(torch.linspace(0.5, 1.5, head_dim))
            layer.self_attn.k_norm.weight.copy_(torch.linspace(1.5, 0.5, head_dim))
    return model


def _rotation_args(mode):
    return SimpleNamespace(
        rotate_mode="hadamard",
        optimized_rotation_path=None,
        tbs=mode == "tbs",
        tbs_block_size=-1,
        naive_block=mode == "naive_block",
        naive_block_size=-1,
        permute=mode == "pbs",
    )


def _configure_rotated_linears(model, mode, block_size):
    quant_utils.add_actquant(model)
    head_dim = model_utils.get_head_dim(model.config)
    for name, wrapper in quant_utils.find_qlayers(model).items():
        if "down_proj" in name:
            if mode == "full":
                wrapper.online_full_had = True
                wrapper.had_K, wrapper.K = hadamard_utils.get_hadK(
                    model.config.intermediate_size
                )
            elif mode == "tbs":
                wrapper.use_block_quant = True
                wrapper.block_size = block_size
            else:
                wrapper.use_perm_block_rotation = True
                wrapper.block_size = block_size
        elif "o_proj" in name:
            wrapper.online_partial_had = True
            wrapper.had_dim = head_dim
            wrapper.had_K, wrapper.K = hadamard_utils.get_hadK(
                model.config.num_attention_heads
            )


def test_qwen3_loader_has_no_missing_or_unexpected_keys(tmp_path, monkeypatch):
    model_path = tmp_path / "Qwen3-tiny"
    original = _tiny_qwen3(head_dim=16, intermediate_size=128)
    original.save_pretrained(model_path)
    original_state = original.state_dict()
    loading_infos = []
    original_from_pretrained = transformers.Qwen3ForCausalLM.from_pretrained

    def from_pretrained_with_info(model_name, **kwargs):
        loaded, loading_info = original_from_pretrained(
            model_name, output_loading_info=True, **kwargs
        )
        loading_infos.append(loading_info)
        return loaded

    monkeypatch.setattr(
        transformers.Qwen3ForCausalLM,
        "from_pretrained",
        staticmethod(from_pretrained_with_info),
    )

    loaded = model_utils.get_model(str(model_path))

    assert isinstance(loaded, model_utils.QWEN3_MODEL)
    assert model_utils.get_model_type(loaded) == model_utils.QWEN3_MODEL
    assert len(loading_infos) == 1
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert loading_infos[0][key] == []
    assert loaded.state_dict().keys() == original_state.keys()
    for name, value in original_state.items():
        assert torch.equal(loaded.state_dict()[name], value), name
    attention = loaded.model.layers[0].self_attn
    assert attention.q_proj.bias is None
    assert attention.k_proj.bias is None
    assert attention.v_proj.bias is None
    assert attention.q_norm.weight.shape == (16,)
    assert attention.k_norm.weight.shape == (16,)
    assert attention.q_norm.variance_epsilon == 3e-6
    assert attention.k_norm.variance_epsilon == 3e-6


def test_qwen2_loader_dispatch_is_unchanged(monkeypatch):
    sentinel = object()
    calls = []

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda model_name, **kwargs: SimpleNamespace(model_type="qwen2"),
    )
    monkeypatch.setattr(
        model_utils,
        "get_qwen2",
        lambda model_name, hf_token: calls.append((model_name, hf_token)) or sentinel,
    )
    monkeypatch.setattr(
        model_utils,
        "get_qwen3",
        lambda model_name, hf_token: pytest.fail("Qwen2 must not use Qwen3 loader"),
    )

    assert model_utils.get_model("Qwen/Qwen2.5-0.5B", "token") is sentinel
    assert calls == [("Qwen/Qwen2.5-0.5B", "token")]
    config = SimpleNamespace(head_dim=None, hidden_size=64, num_attention_heads=4)
    assert model_utils.get_head_dim(config) == 16


@pytest.mark.parametrize("replace_only", [False, True])
def test_qwen3_layernorm_replacement_preserves_qk_norms(replace_only):
    model = _tiny_qwen3(head_dim=128)
    layer = model.model.layers[0]
    q_norm = layer.self_attn.q_norm
    k_norm = layer.self_attn.k_norm
    q_weight = q_norm.weight.detach().clone()
    k_weight = k_norm.weight.detach().clone()

    if replace_only:
        rotation_utils.replace_layernorms_only(model)
    else:
        rotation_utils.fuse_layer_norms(model)

    assert isinstance(model.model.norm, model_utils.RMSN)
    assert isinstance(layer.input_layernorm, model_utils.RMSN)
    assert isinstance(layer.post_attention_layernorm, model_utils.RMSN)
    for norm in (
        model.model.norm,
        layer.input_layernorm,
        layer.post_attention_layernorm,
    ):
        assert norm.eps == 3e-6
        assert norm.upcast_bfloat16
    assert layer.self_attn.q_norm is q_norm
    assert layer.self_attn.k_norm is k_norm
    assert isinstance(q_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm)
    assert isinstance(k_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm)
    assert q_norm.weight.shape == (128,)
    assert k_norm.weight.shape == (128,)
    assert q_norm.variance_epsilon == 3e-6
    assert k_norm.variance_epsilon == 3e-6
    assert torch.equal(q_norm.weight, q_weight)
    assert torch.equal(k_norm.weight, k_weight)


def test_qk_rotation_wrapper_uses_qwen3_4b_head_dim():
    config = transformers.Qwen3Config(
        hidden_size=2560,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=1,
        head_dim=128,
    )
    wrapper = rotation_utils.QKRotationWrapper(
        lambda q, k: (q, k),
        config,
        k_bits=16,
        k_groupsize=128,
        k_sym=True,
        k_clip_ratio=1.0,
        use_block_quant=False,
    )
    torch.manual_seed(11)
    q = torch.randn(1, 32, 3, 128)
    k = torch.randn(1, 8, 3, 128)

    rotated_q, rotated_k = wrapper(q, k)

    q_by_kv_group = q.reshape(1, 8, 4, 3, 128)
    rotated_q_by_kv_group = rotated_q.reshape(1, 8, 4, 3, 128)
    expected_scores = q_by_kv_group @ k.unsqueeze(2).transpose(-1, -2)
    actual_scores = rotated_q_by_kv_group @ rotated_k.unsqueeze(2).transpose(-1, -2)
    torch.testing.assert_close(actual_scores, expected_scores, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("mode", ["full", "tbs", "naive_block", "pbs"])
def test_qwen3_w16a16kv16_rotation_preserves_logits(monkeypatch, mode):
    model = _tiny_qwen3(head_dim=128)
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    with torch.no_grad():
        expected = model(input_ids).logits
    rotated = copy.deepcopy(model)
    head_dims = []
    original_rotate_ov_proj = rotation_utils.rotate_ov_proj

    def checked_rotate_ov_proj(layer, model_type, head_num, head_dim):
        head_dims.append(head_dim)
        return original_rotate_ov_proj(layer, model_type, head_num, head_dim)

    monkeypatch.setattr(rotation_utils, "rotate_ov_proj", checked_rotate_ov_proj)

    rotation_utils.fuse_layer_norms(rotated)
    rotation_utils.rotate_model(rotated, _rotation_args(mode))
    if mode == "pbs":
        permutation = torch.randperm(rotated.config.intermediate_size)
        permutation_utils.apply_permutations(rotated, {0: permutation})
        for layer in model_utils.get_layers(rotated):
            rotation_utils.apply_block_had_to_mlp_output(
                layer, model_utils.QWEN3_MODEL, 128
            )
    _configure_rotated_linears(rotated, mode, 128)
    rotated.eval()
    with torch.no_grad():
        actual = rotated(input_ids).logits

    attention = rotated.model.layers[0].self_attn
    assert head_dims == [128]
    assert model_utils.get_head_dim(rotated.config) == 128
    assert attention.v_proj.module.out_features == 2 * 128
    assert attention.o_proj.module.in_features == 4 * 128
    assert isinstance(
        attention.q_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm
    )
    assert isinstance(
        attention.k_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm
    )
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPTQ requires CUDA")
@pytest.mark.parametrize("quant_method", ["rtn", "gptq"])
def test_qwen3_w4a4kv16_rtn_gptq_smoke(quant_method):
    model = _tiny_qwen3(head_dim=128)
    model.seqlen = 8
    rotation_utils.fuse_layer_norms(model)
    rotation_utils.rotate_model(model, _rotation_args("full"))
    _configure_rotated_linears(model, "full", 128)
    args = SimpleNamespace(
        nsamples=1,
        w_bits=4,
        w_asym=False,
        w_clip=False,
        w_groupsize=-1,
        int8_down_proj=False,
        percdamp=0.01,
        act_order=False,
    )
    device = torch.device("cuda")
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    if quant_method == "rtn":
        quantizers = gptq_utils.rtn_fwrd(model, device, args)
    else:
        quantizers = gptq_utils.gptq_fwrd(model, [(input_ids, input_ids)], device, args)

    assert len(quantizers) == 7
    for name, wrapper in quant_utils.find_qlayers(
        model, layers=[quant_utils.ActQuantWrapper]
    ).items():
        wrapper.quantizer.configure(bits=4, groupsize=-1, sym=True, clip_ratio=1.0)
        if "v_proj" in name:
            assert wrapper.out_quantizer.bits == 16
    model.eval()
    with torch.no_grad():
        logits = model(input_ids).logits
    assert logits.shape == (1, 8, 128)
    assert torch.isfinite(logits).all()
    attention = model.model.layers[0].self_attn
    assert isinstance(
        attention.q_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm
    )
    assert isinstance(
        attention.k_norm, transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="calibration smoke uses CUDA")
def test_qwen3_permutation_calibration_smoke():
    model = _tiny_qwen3(head_dim=128)
    model.seqlen = 8
    rotation_utils.fuse_layer_norms(model)
    rotation_utils.rotate_model(model, _rotation_args("full"))
    quant_utils.add_actquant(model)
    args = SimpleNamespace(
        permute_block_size=-1,
        permute_nsamples=1,
        optimized_rotation_path=None,
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    permutations, block_size = permutation_utils.calibrate(
        model,
        [(input_ids, input_ids)],
        torch.device("cuda"),
        args,
    )

    assert block_size == 128
    assert model.model.layers[0].self_attn.o_proj.online_partial_had
    assert set(permutations) == {"zigzag", "massdiff", "absmax", "random"}
    for by_layer in permutations.values():
        assert set(by_layer) == {0}
        permutation = by_layer[0]
        assert permutation.shape == (model.config.intermediate_size,)
        assert torch.equal(
            torch.sort(permutation).values,
            torch.arange(model.config.intermediate_size),
        )


def test_qwen3_rmsn_matches_native_bfloat16():
    torch.manual_seed(13)
    native = transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm(64, eps=3e-6).to(
        torch.bfloat16
    )
    fused = model_utils.RMSN(64, eps=3e-6, upcast_bfloat16=True)
    hidden_states = torch.randn(2, 3, 64).bfloat16()

    actual = fused(hidden_states)
    expected = native(hidden_states)

    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
