"""End-to-end true-quantization checkpoint builder for Llama (QuaRot + TBS-int).

Pipeline:

  1. Load FP16 Llama from ``--pretrained_path_or_name``.
  2. Fuse LayerNorm affines into adjacent linears, swap RMSNorm → weight-less
     RMSN.
  3. Apply random Hadamard rotation Q to embeddings, lm_head, and per-layer
     attn/MLP weights. For ``--method tbs`` the down_proj fold uses a
     block-size-128 Hadamard (matches the runtime block H inside
     ``TbsIntDownProj``); for ``--method quarot`` it uses the full
     intermediate-size Hadamard.
  4. GPTQ (or RTN) to per-channel symmetric INT4 weights.
  5. Repack the state_dict into the runtime model's key layout:
       - drop ``input_layernorm.weight`` / ``post_attention_layernorm.weight``
         (RMSN has no scale)
       - rename ``mlp.down_proj`` and ``self_attn.o_proj`` to match the
         Sequential wrapping in QuarotLlamaMLP / QuarotLlamaAttention
         (down_proj: stays a single module under ``--method tbs``)
       - pack each quantized weight to INT4 uint8 + emit the per-channel
         ``weight_scales`` (or ``b_scales`` for TBS-int down_proj).
  6. Save via HF ``save_pretrained``.

Usage:

  python -m e2e.quantize_llama_checkpoint \\
      --pretrained_path_or_name meta-llama/Llama-2-7b-hf \\
      --save_path ./ckpts/llama-2-7b-quarot \\
      --method quarot

  python -m e2e.quantize_llama_checkpoint \\
      --pretrained_path_or_name meta-llama/Llama-2-7b-hf \\
      --save_path ./ckpts/llama-2-7b-tbs-int \\
      --method tbs
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import transformers

from .checkpoint_utils import data_utils, gptq_utils, rotation_utils
from .quantized_llama import modeling_llama, modeling_mistral
from .quarot.functional import pack_i4


SUPPORTED_MODELS = [
    "meta-llama/Llama-2-7b-hf",
    "meta-llama/Llama-2-13b-hf",
    "meta-llama/Llama-2-70b-hf",
    "meta-llama/Meta-Llama-3-8B",
    "meta-llama/Meta-Llama-3-70B",
    "mistralai/Mistral-7B-Instruct-v0.3",
]
SUPPORTED_DATASETS = ["wikitext2", "ptb", "c4"]


# Per-model-type runtime model + config classes. The pipeline is
# architecture-agnostic at the rotation/GPTQ stage — only the runtime model
# selection differs.
MODEL_REGISTRY = {
    "llama": (
        modeling_llama.QuarotLlamaForCausalLM,
        modeling_llama.QuarotLlamaConfig,
        "modeling_llama.py",
    ),
    "mistral": (
        modeling_mistral.QuarotMistralForCausalLM,
        modeling_mistral.QuarotMistralConfig,
        "modeling_mistral.py",
    ),
}


# Per-method state_dict key remapping. For QuaRot, down_proj and o_proj are
# wrapped in nn.Sequential, so the inner Linear's weight key shifts.
KEY_MAPS_QUAROT = {
    "mlp.down_proj": "mlp.down_proj.2",  # Sequential(OnlineHadamard, Quantizer, Linear4bit)
    "self_attn.o_proj": "self_attn.o_proj.1",  # Sequential(Quantizer, Linear4bit)
}
# For TBS-int, down_proj is a single TbsIntDownProj module — no rename needed
# for it. o_proj is still wrapped (TBS only modifies down_proj).
KEY_MAPS_TBS = {
    "self_attn.o_proj": "self_attn.o_proj.1",
}

DROP_LAYERNORM_KEYS = {
    "post_attention_layernorm.weight",
    "input_layernorm.weight",
    # ``model.norm.weight`` is fused into ``lm_head.weight`` by
    # ``fuse_ln_linear`` (no bias), and the runtime ``model.norm`` is a
    # weight-less ``quarot.nn.RMSNorm`` — so the source key is unexpected.
    "model.norm.weight",
}


def _remap_key(key: str, key_map: dict[str, str]) -> str:
    new = key
    for old, replacement in key_map.items():
        new = new.replace(old, replacement)
    return new


def _keep_key(key: str) -> bool:
    return all(bad not in key for bad in DROP_LAYERNORM_KEYS)


def main(args):
    method = args.method
    assert method in ("quarot", "tbs"), f"unknown --method {method!r}"
    transformers.set_seed(args.seed)

    # Detect model type (llama / mistral / ...) before loading the heavy weights.
    pre_cfg = transformers.AutoConfig.from_pretrained(args.pretrained_path_or_name)
    model_type = pre_cfg.model_type
    if model_type not in MODEL_REGISTRY:
        raise NotImplementedError(
            f"model_type={model_type!r} not supported. "
            f"Supported: {list(MODEL_REGISTRY)}"
        )
    runtime_cls, config_cls, modeling_filename = MODEL_REGISTRY[model_type]
    print(
        f"[e2e] method={method}, model_type={model_type}, "
        f"path={args.pretrained_path_or_name}"
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.pretrained_path_or_name, torch_dtype=torch.float16
    )
    model.seqlen = 2048

    device = (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )

    # ── 1-2. Fuse LayerNorms ──
    rotation_utils.fuse_layer_norms(model)

    # ── 3. Hadamard rotation ──
    tbs_block_size = 128 if method == "tbs" else None
    rotation_utils.rotate_model(model, tbs_block_size=tbs_block_size)

    # ── 4. Weight quantization (GPTQ or RTN) ──
    if not args.w_rtn:
        trainloader = data_utils.get_loaders(
            args.cal_dataset,
            nsamples=args.nsamples,
            seed=args.seed,
            model=args.pretrained_path_or_name,
            seqlen=model.seqlen,
            eval_mode=False,
            c4_data_dir=args.c4_data_dir,
        )
        quantizers = gptq_utils.gptq_fwrd(model, trainloader, device, args)
    else:
        quantizers = gptq_utils.rtn_fwrd(model, device, args)

    # ── 5. Repack state_dict ──
    old_dict = model.state_dict()
    key_map = KEY_MAPS_TBS if method == "tbs" else KEY_MAPS_QUAROT

    new_dict: dict[str, torch.Tensor] = {
        _remap_key(k, key_map): v for k, v in old_dict.items() if _keep_key(k)
    }

    for qkey, quantizer in quantizers.items():
        new_qkey = _remap_key(qkey, key_map)  # e.g. "model.layers.0.mlp.down_proj"
        weight_key = f"{new_qkey}.weight"
        if weight_key not in new_dict:
            raise KeyError(
                f"GPTQ quantizer {qkey!r} → {weight_key!r} not in state_dict"
            )

        weight_matrix = new_dict[weight_key]
        scale = quantizer.scale  # [N, 1] fp16 typically
        int_rounded = (weight_matrix / scale).round().to(torch.int8)
        packed = pack_i4(int_rounded)  # [N, K/2] uint8

        # In TBS, only ``down_proj`` uses ``b_scales`` (fp32 [N]) — that goes
        # through ``TbsIntDownProj`` calling tbsgemm_w4a4_blockint. The other
        # 5 quantized linears (q/k/v/o/up/gate) keep ``quarot.nn.Linear4bit``
        # (microbench showed tbsgemm has no advantage over QuaRot's CUTLASS
        # GEMM at K=4096) and so retain the QuaRot ``weight_scales`` (fp16
        # [N, 1]) format.
        is_tbs_down = method == "tbs" and qkey.endswith("mlp.down_proj")
        if is_tbs_down:
            new_dict[weight_key] = packed
            new_dict[f"{new_qkey}.b_scales"] = scale.view(-1).float().cpu()
        else:
            new_dict[weight_key] = packed
            new_dict[f"{new_qkey}.weight_scales"] = scale.to(weight_matrix.dtype).cpu()

    # ── 6. Build runtime model & load state_dict ──
    config = config_cls.from_pretrained(args.pretrained_path_or_name)
    config.quant_method = method
    config._attn_implementation = "eager"  # avoid SDPA/flash for portability

    torch.set_default_dtype(torch.float16)
    with transformers.modeling_utils.no_init_weights():
        new_model = runtime_cls(config=config)

    result = new_model.load_state_dict(new_dict, strict=False)
    # ``had_rem_dim`` is a registered buffer of OnlineHadamard (initialized
    # in __init__ from get_hadK), so we expect it as a "missing" key — not
    # a problem.
    bad_missing = [k for k in result.missing_keys if "had_rem_dim" not in k]
    assert not bad_missing, f"missing keys after load: {bad_missing}"
    assert not result.unexpected_keys, f"unexpected keys: {result.unexpected_keys}"

    new_model = new_model.cpu()

    # ── Save ──
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    new_model.save_pretrained(save_path)

    # Patch config.json so that ``method`` is preserved on reload.
    cfg_path = save_path / "config.json"
    with cfg_path.open() as f:
        cfg = json.load(f)
    cfg["quant_method"] = method
    cfg["model_type"] = config.model_type  # e.g. "llama_quarot" or "mistral_quarot"
    with cfg_path.open("w") as f:
        json.dump(cfg, f, indent=2)

    # Drop a copy of the runtime modeling file next to the checkpoint.
    shutil.copy(
        Path(__file__).resolve().parent / "quantized_llama" / modeling_filename,
        save_path / modeling_filename,
    )

    print(f"[e2e] saved {method} checkpoint → {save_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--pretrained_path_or_name",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help=f"Built-in models: {SUPPORTED_MODELS}",
    )
    p.add_argument("--save_path", type=str, required=True)
    p.add_argument(
        "--method",
        type=str,
        default="quarot",
        choices=["quarot", "tbs"],
        help="quarot = full Hadamard + per-token INT4; "
        "tbs = block-128 Hadamard + per-(token, block) INT4 + INT-ratio kernel.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--cal_dataset",
        type=str,
        default="wikitext2",
        choices=SUPPORTED_DATASETS,
    )
    p.add_argument(
        "--c4_data_dir",
        type=str,
        default=None,
        help="Optional local C4 root containing en/c4-train and en/c4-validation shards.",
    )
    p.add_argument("--nsamples", type=int, default=128)

    p.add_argument("--w_groupsize", type=int, default=-1)
    p.add_argument(
        "--w_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Asymmetric weight quantization (default: symmetric).",
    )
    p.add_argument(
        "--w_rtn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use RTN instead of GPTQ.",
    )
    p.add_argument(
        "--w_clip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="MSE clipping inside WeightQuantizer.find_params.",
    )
    p.add_argument(
        "--act_order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="GPTQ act-order.",
    )
    p.add_argument("--percdamp", type=float, default=0.01)
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.w_bits = 4
    main(args)
