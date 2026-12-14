import model_utils
import torch
import typing
import utils
import transformers
import tqdm, math
import quant_utils
from hadamard_utils import (
    random_hadamard_matrix,
    apply_exact_had_to_linear,
    is_pow2,
    hadamard_transform_safe,
)


def fuse_ln_linear(
    layernorm: torch.nn.Module, linear_layers: typing.Iterable[torch.nn.Linear]
) -> None:
    """
    fuse the linear operations in Layernorm into the adjacent linear blocks.
    """
    for linear in linear_layers:
        linear_dtype = linear.weight.dtype

        # Calculating new weight and bias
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


def bake_mean_into_linear(linear: torch.nn.Linear) -> None:
    """
    This function takes a linear layer and subtracts the means from the
    weights and biases. This will result in the linear layer performing
    the mean substitution which is usually done inside layernorm.
    """
    linear_dtype = linear.weight.dtype
    W_ = linear.weight.data.double()
    linear.weight.data = W_ - W_.mean(dim=-2, keepdim=True)
    linear.weight.data = linear.weight.data.to(linear_dtype)
    if linear.bias is not None:
        b_ = linear.bias.data.double()
        linear.bias.data = b_ - b_.mean()
        linear.bias.data = linear.bias.data.to(linear_dtype)


def fuse_layer_norms(model):
    model_type = model_utils.get_model_type(model)

    # Untie lm_head from embed_tokens BEFORE any weight-modifying step.
    # If we don't untie:
    #   - fuse_ln_linear(pre_head_layernorm, [lm_head]) writes back into the shared tensor
    #     and pollutes embed_tokens.
    #   - rotate_embeddings + rotate_head would multiply Q twice into the shared tensor.
    # Must run here (outside @torch.inference_mode), otherwise the new Parameter is an
    # inference tensor and later F.linear raises "Inference tensors do not track version counter".
    if getattr(model.config, "tie_word_embeddings", False):
        lm_head = model_utils.get_lm_head(model, model_type)
        if model_type == model_utils.OPT_MODEL:
            embed = model.model.decoder.embed_tokens
        else:
            embed = model.model.embed_tokens
        if lm_head.weight.data_ptr() == embed.weight.data_ptr():
            lm_head.weight = torch.nn.Parameter(lm_head.weight.data.clone())

    kwargs = {"model": model, "model_type": model_type}

    # Qwen3 RMSNorm has no mean subtraction, so centering embeddings changes logits.
    if model_type != model_utils.QWEN3_MODEL:
        for W in model_utils.get_embeddings(**kwargs):
            W_ = W.weight.data.double()
            W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)

    layers = model_utils.get_transformer_layers(**kwargs)

    # Fuse the linear operations in Layernorm into the adjacent linear blocks.
    for layer in layers:
        # fuse the input layernorms into the linear layers
        if model_type in (
            model_utils.LLAMA_MODEL,
            model_utils.QWEN2_MODEL,
            model_utils.QWEN3_MODEL,
            model_utils.MISTRAL_MODEL,
        ):
            fuse_ln_linear(
                layer.post_attention_layernorm, [layer.mlp.up_proj, layer.mlp.gate_proj]
            )
            fuse_ln_linear(
                layer.input_layernorm,
                [
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                ],
            )
        elif model_type == model_utils.OPT_MODEL:
            fuse_ln_linear(
                layer.self_attn_layer_norm,
                [
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                ],
            )
            fuse_ln_linear(layer.final_layer_norm, [layer.fc1])
        else:
            raise ValueError(f"Unknown model type {model_type}")

        if model_type == model_utils.OPT_MODEL:
            bake_mean_into_linear(layer.self_attn.out_proj)
            bake_mean_into_linear(layer.fc2)

    fuse_ln_linear(
        model_utils.get_pre_head_layernorm(**kwargs),
        [model_utils.get_lm_head(**kwargs)],
    )

    _replace_rmsnorm_with_rmsn(model)


def _replace_rmsnorm_with_rmsn(model):
    """Swap input/post/final norms for RMSN after fusion or checkpoint reload.
    Qwen3 per-head Q/K norms retain their native modules and parameters."""
    model_type = model_utils.get_model_type(model)
    if model_type == model_utils.QWEN3_MODEL:
        model.model.norm = model_utils.RMSN(
            model.config.hidden_size,
            model.model.norm.variance_epsilon,
            upcast_bfloat16=True,
        )
        for layer in model_utils.get_layers(model):
            layer.input_layernorm = model_utils.RMSN(
                model.config.hidden_size,
                layer.input_layernorm.variance_epsilon,
                upcast_bfloat16=True,
            )
            layer.post_attention_layernorm = model_utils.RMSN(
                model.config.hidden_size,
                layer.post_attention_layernorm.variance_epsilon,
                upcast_bfloat16=True,
            )
        return
    if model_type == model_utils.LLAMA_MODEL:
        rmsnorm_cls = transformers.models.llama.modeling_llama.LlamaRMSNorm
    elif model_type == model_utils.QWEN2_MODEL:
        rmsnorm_cls = transformers.models.qwen2.modeling_qwen2.Qwen2RMSNorm
    elif model_type == model_utils.MISTRAL_MODEL:
        rmsnorm_cls = transformers.models.mistral.modeling_mistral.MistralRMSNorm
    else:
        rmsnorm_cls = torch.nn.LayerNorm
    model_utils.replace_modules(
        model,
        rmsnorm_cls,
        lambda _: model_utils.RMSN(model.config.hidden_size),
        replace_layers=False,
    )


def replace_layernorms_only(model):
    """Skip the weight-level layernorm fusion and only do the RMSNorm -> RMSN
    module swap. Used when loading a quantized model whose dumped state already
    has the layernorm weights folded into adjacent linear weights, so that the
    saved state_dict's keys/shapes line up with the runtime model.
    """
    if getattr(model.config, "tie_word_embeddings", False):
        # Same untie as fuse_layer_norms — needed because the dumped state was
        # produced after untying, and load_state_dict requires matching params.
        model_type = model_utils.get_model_type(model)
        lm_head = model_utils.get_lm_head(model, model_type)
        if model_type == model_utils.OPT_MODEL:
            embed = model.model.decoder.embed_tokens
        else:
            embed = model.model.embed_tokens
        if lm_head.weight.data_ptr() == embed.weight.data_ptr():
            lm_head.weight = torch.nn.Parameter(lm_head.weight.data.clone())
    _replace_rmsnorm_with_rmsn(model)


def random_orthogonal_matrix(size, device):
    """
    Generate a random orthogonal matrix of the specified size.
    First, we generate a random matrix with entries from a standard distribution.
    Then, we use QR decomposition to obtain an orthogonal matrix.
    Finally, we multiply by a diagonal matrix with diag r to adjust the signs.

    Args:
    size (int): The size of the matrix (size x size).

    Returns:
    torch.Tensor: An orthogonal matrix of the specified size.
    """
    torch.cuda.empty_cache()
    random_matrix = torch.randn(size, size, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(random_matrix)
    q *= torch.sign(torch.diag(r)).unsqueeze(0)
    return q


def get_orthogonal_matrix(size, mode, device=utils.DEV):
    if mode == "random":
        return random_orthogonal_matrix(size, device)
    elif mode == "hadamard":
        return random_hadamard_matrix(size, device)
    else:
        raise ValueError(f"Unknown mode {mode}")


def rotate_embeddings(model, Q: torch.Tensor) -> None:
    # Rotate the embeddings.
    model_type = model_utils.model_type_extractor(model)
    for W in model_utils.get_embeddings(model, model_type):
        dtype = W.weight.data.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_inputs(layer, Q, model_type) -> None:
    # Rotate the WQ, WK and WV matrices of the self-attention layer.
    for W in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
        dtype = W.weight.dtype
        W_ = W.weight.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_attention_output(layer, Q, model_type) -> None:
    # Rotate output matrix of the self-attention layer.
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        W = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.self_attn.out_proj
    else:
        raise ValueError(f"Unknown model type {model_type}")

    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def rotate_mlp_input(layer, Q, model_type):
    # Rotate the MLP input weights.
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        mlp_inputs = [layer.mlp.up_proj, layer.mlp.gate_proj]
    elif model_type == model_utils.OPT_MODEL:
        mlp_inputs = [layer.fc1]
    else:
        raise ValueError(f"Unknown model type {model_type}")
    for W in mlp_inputs:
        dtype = W.weight.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_mlp_output(layer, Q, model_type, tbs_block_size=None, skip_h=False):
    # Rotate the MLP output weights and bias.
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        W = layer.mlp.down_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.fc2
    else:
        raise ValueError(f"Unknown model type {model_type}")
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    if not skip_h:
        # In --permute mode the H fold is deferred until AFTER apply_permutations
        # has folded P into the input cols, so the final transform is
        # W_down = Q.T @ W_orig @ P @ H_block (block H is applied LAST). See
        # apply_block_had_to_mlp_output and main.py for the post-permute step.
        if tbs_block_size is not None:
            # TBS: per-block Hadamard along input dim, matching the online TBS forward.
            apply_exact_had_to_linear(W, had_dim=tbs_block_size, output=False)
        else:
            apply_exact_had_to_linear(
                W, had_dim=-1, output=False
            )  # apply exact (inverse) hadamard on the weights of mlp output
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)


def matmul_hadU_cuda_had(X, hadK, transpose=False):
    """
    Apply hadamard transformation.
    It reshapes X and applies Walsh-Hadamard transform to the last dimension.
    Then, it will multiply the retult by another hadamard matrix.
    """
    from hadamard_utils import hadamard_transform_safe

    n = X.shape[-1]
    K = hadK.shape[-1]

    if transpose:
        hadK = hadK.T.contiguous()
    compute_dev = torch.device("cuda") if torch.cuda.is_available() else X.device
    input = X.float().to(compute_dev).view(-1, K, n // K)
    input = hadamard_transform_safe(input.contiguous(), scale=1 / math.sqrt(n))
    input = hadK.to(input.device).to(input.dtype) @ input
    return input.to(X.device).to(X.dtype).reshape(X.shape)


def rotate_faster_down_proj(layer, model_type, hardK):
    if model_type == model_utils.LLAMA_MODEL:
        W = layer.mlp.down_proj
    else:
        raise ValueError("Faster MLP is onlu supported for LLaMa models!")

    dtype = W.weight.data.dtype
    compute_dev = torch.device("cuda") if torch.cuda.is_available() else W.weight.device
    W.weight.data = matmul_hadU_cuda_had(W.weight.data.float().to(compute_dev), hardK)
    W.weight.data = W.weight.data.to(device="cpu", dtype=dtype)


def rotate_head(model, Q: torch.Tensor) -> None:
    # Rotate the head.
    W = model_utils.get_lm_head(
        model, model_type=model_utils.model_type_extractor(model)
    )
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)


def rotate_ov_proj(layer, model_type, head_num, head_dim):
    v_proj = layer.self_attn.v_proj
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        o_proj = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        o_proj = layer.self_attn.out_proj
    else:
        raise ValueError(f"Unknown model type {model_type}")

    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    # Fold full Hadamard (H_{n_h} ⊗ H_{d_h}) into o_proj input dim. The head-dim
    # factor cancels v_proj's rotation through attention; the cross-head factor
    # H_{n_h} is applied online before o_proj (matching upstream QuaRot and e2e/).
    apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)


def apply_block_had_to_mlp_output(layer, model_type, block_size):
    """Fold a block Hadamard into down_proj's input dim. Used in --permute mode
    AFTER apply_permutations has folded P into the input cols, so the final
    transform is W_down = Q.T @ W_orig @ P @ H_block (P first, then H_block).
    Companion to rotate_mlp_output(skip_h=True).
    """
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        W = layer.mlp.down_proj
    elif model_type == model_utils.OPT_MODEL:
        W = layer.fc2
    else:
        raise ValueError(f"Unknown model type {model_type}")
    apply_exact_had_to_linear(W, had_dim=block_size, output=False)


@torch.inference_mode()
def rotate_model(model, args):
    learned = None
    if getattr(args, "optimized_rotation_path", None):
        learned = torch.load(args.optimized_rotation_path, map_location="cpu")
        H = model.config.hidden_size
        D_h = model_utils.get_head_dim(model.config)
        N_L = model.config.num_hidden_layers
        assert learned["R1"].shape == (
            H,
            H,
        ), f"R1 shape mismatch: {learned['R1'].shape} != ({H}, {H})"
        assert (
            len(learned["R2"]) == N_L
        ), f"R2 count mismatch: {len(learned['R2'])} != {N_L}"
        assert all(r.shape == (D_h, D_h) for r in learned["R2"]), "R2 shape mismatch"

    if learned is not None:
        Q = learned["R1"].to(utils.DEV).to(torch.float64)
    else:
        Q = get_orthogonal_matrix(model.config.hidden_size, args.rotate_mode)
    config = model.config
    num_heads = config.num_attention_heads
    head_dim = model_utils.get_head_dim(config)

    model_type = model_utils.model_type_extractor(model)
    rotate_embeddings(model, Q)
    rotate_head(model, Q)
    utils.cleanup_memory()
    layers = model_utils.get_transformer_layers(model, model_type=model_type)
    tbs_block_size = None
    if getattr(args, "tbs", False):
        tbs_block_size = args.tbs_block_size if args.tbs_block_size > 0 else head_dim
    elif getattr(args, "naive_block", False):
        tbs_block_size = (
            args.naive_block_size if args.naive_block_size > 0 else head_dim
        )
    skip_mlp_h = bool(getattr(args, "permute", False))
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layers[idx], Q, model_type)
        rotate_attention_output(layers[idx], Q, model_type)
        rotate_mlp_input(layers[idx], Q, model_type)
        rotate_mlp_output(
            layers[idx], Q, model_type, tbs_block_size=tbs_block_size, skip_h=skip_mlp_h
        )
        if learned is not None:
            R2_i = learned["R2"][idx].to(utils.DEV).to(torch.float64)
            rotate_ov_proj_with_R2(layers[idx], model_type, num_heads, head_dim, R2_i)
        else:
            rotate_ov_proj(layers[idx], model_type, num_heads, head_dim)


@torch.inference_mode
def online_rotate(module, inp):
    x = torch.nn.functional.linear(inp[0], module.Q)
    return (x,) + inp[1:]


def register_online_rotation(module, Q: torch.Tensor):
    assert not hasattr(module, "Q")
    module.register_buffer(
        "Q", Q.T.to(module.weight.data)
    )  # Note F.linear(x, A) performs x@A.T

    # We use forward_pre_hook because we capture the input using forward_hook, which could then capture the rotated input.
    # If we implement in the forward() the un-rotated original input will be captured.
    module.rotate_handle = module.register_forward_pre_hook(online_rotate)


class QKRotationWrapper(torch.nn.Module):
    def __init__(self, func, config, *args, **kwargs):
        super().__init__()
        self.config = config
        head_dim = model_utils.get_head_dim(config)
        assert is_pow2(
            head_dim
        ), "Only power of 2 head_dim is supported for K-cache Quantization!"
        self.func = func
        self.k_quantizer = quant_utils.ActQuantizer()
        self.k_block_quantizer = quant_utils.BlockActQuantizer()
        self.k_bits = 16
        self.use_block_quant = (
            kwargs.get("use_block_quant", False) if kwargs is not None else False
        )
        if kwargs is not None:
            assert kwargs["k_groupsize"] in [
                -1,
                head_dim,
            ], f"Only token-wise/{head_dim}g quantization is supported for K-cache"
            self.k_bits = kwargs["k_bits"]
            self.k_groupsize = kwargs["k_groupsize"]
            self.k_sym = kwargs["k_sym"]
            self.k_clip_ratio = kwargs["k_clip_ratio"]
            self.k_quantizer.configure(
                bits=self.k_bits,
                groupsize=-1,
                sym=self.k_sym,
                clip_ratio=self.k_clip_ratio,
            )
            self.k_block_quantizer.configure(
                bits=self.k_bits, sym=self.k_sym, clip_ratio=self.k_clip_ratio
            )

    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        q = hadamard_transform_safe(q.float(), scale=1 / math.sqrt(q.shape[-1])).to(
            dtype
        )
        k = hadamard_transform_safe(k.float(), scale=1 / math.sqrt(k.shape[-1])).to(
            dtype
        )
        (bsz, num_heads, seq_len, head_dim) = k.shape
        kv_hidden_size = (
            num_heads * head_dim
        )  # GQA: num_kv_heads * head_dim, not config.hidden_size

        if self.use_block_quant:
            # Per-head block quantization: each head is a block.
            # k layout is (bsz, num_kv_heads, seq_len, head_dim); we need (bsz*seq_len, num_kv_heads, head_dim)
            # so the per-token block ([num_kv_heads, head_dim]) is contiguous. Must transpose first
            # — a plain reshape would scramble token ordering.
            k_blocks = (
                k.transpose(1, 2)
                .contiguous()
                .reshape(bsz * seq_len, num_heads, head_dim)
            )
            self.k_block_quantizer.find_params(k_blocks)
            k_quant = self.k_block_quantizer.quantize(k_blocks)
            k = (
                self.k_block_quantizer.dequantize(k_quant)
                .reshape(bsz, seq_len, num_heads, head_dim)
                .transpose(1, 2)
                .contiguous()
                .to(q)
            )
        elif self.k_groupsize == -1:  # token-wise quantization
            token_wise_k = k.transpose(1, 2).reshape(-1, kv_hidden_size)
            self.k_quantizer.find_params(token_wise_k)
            k = (
                self.k_quantizer(token_wise_k)
                .reshape((bsz, seq_len, num_heads, head_dim))
                .transpose(1, 2)
                .to(q)
            )
        else:  # head-wise quantization
            per_head_k = k.view(-1, head_dim)
            self.k_quantizer.find_params(per_head_k)
            k = (
                self.k_quantizer(per_head_k)
                .reshape((bsz, num_heads, seq_len, head_dim))
                .to(q)
            )

        self.k_quantizer.free()

        return q, k


def add_qk_rotation_wrapper_after_function_call_in_forward(
    module, function_name, *args, **kwargs
):
    """
    This function adds a rotation wrapper after the output of a function call in forward.
    Only calls directly in the forward function are affected. calls by other functions called in forward are not affected.
    """
    import monkeypatch
    import functools

    attr_name = f"{function_name}_qk_rotation_wrapper"
    assert not hasattr(module, attr_name)
    wrapper = monkeypatch.add_wrapper_after_function_call_in_method(
        module,
        "forward",
        function_name,
        functools.partial(QKRotationWrapper, *args, **kwargs),
    )
    setattr(module, attr_name, wrapper)


def rotate_ov_proj_with_R2(layer, model_type, head_num, head_dim, R2):
    """SpinQuant-style head-wise R2 fold (replaces head-wise Hadamard on v_proj output
    and o_proj input with the trained per-layer R2)."""
    v = layer.self_attn.v_proj
    if model_type in (
        model_utils.LLAMA_MODEL,
        model_utils.QWEN2_MODEL,
        model_utils.QWEN3_MODEL,
        model_utils.MISTRAL_MODEL,
    ):
        o = layer.self_attn.o_proj
    elif model_type == model_utils.OPT_MODEL:
        o = layer.self_attn.out_proj
    else:
        raise ValueError(f"Unknown model type {model_type}")
    apply_R2_to_linear(v, R2, on_output=True, head_dim=head_dim)
    # o_proj uses R2.T to cancel v_proj's R2 rotation (R2^T @ R2 = I for orth. matrices)
    apply_R2_to_linear(o, R2.T, on_output=False, head_dim=head_dim)


def apply_R2_to_linear(module, R2, on_output, head_dim):
    """Head-wise R2 fold into a Linear's weight.
    Equivalent to apply_exact_had_to_linear with had_dim=head_dim,
    but uses the trained R2 matrix instead of the Walsh-Hadamard matrix.
    """
    assert R2.shape == (
        head_dim,
        head_dim,
    ), f"R2 shape {R2.shape} != ({head_dim}, {head_dim})"
    W = module.weight.data
    dtype = W.dtype
    dev = W.device
    compute_dev = torch.device("cuda") if torch.cuda.is_available() else dev
    R2_d = R2.to(compute_dev).double()
    W_d = W.double().to(compute_dev)
    if on_output:
        # v_proj: (n_kv * Dh, in). Reshape to (n_kv, Dh, in), left-multiply by R2.
        n_kv = W_d.shape[0] // head_dim
        W_d = (R2_d @ W_d.view(n_kv, head_dim, -1)).reshape(n_kv * head_dim, -1)
        if module.bias is not None:
            b_d = module.bias.data.double().to(compute_dev).view(n_kv, head_dim)
            b_d = (R2_d @ b_d.unsqueeze(-1)).squeeze(-1).reshape(n_kv * head_dim)
            module.bias.data = b_d.to(device=dev, dtype=module.bias.dtype)
    else:
        # o_proj: (out, n_h * Dh). Reshape to (out, n_h, Dh), right-multiply by R2.
        # Bias is on output dim, not affected by input-dim head-wise R2.
        n_h = W_d.shape[1] // head_dim
        W_d = (W_d.view(-1, n_h, head_dim) @ R2_d).reshape(-1, n_h * head_dim)
    module.weight.data = W_d.to(device=dev, dtype=dtype)
