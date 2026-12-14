"""
Standalone calibration script for the down_proj input permutation
(MixQuant / DuQuant style).

Computes per-layer permutations for ALL algorithms (massdiff / zigzag / absmax /
random) in a single pass and saves them to one cache file. The fake-quant
pipeline (`main.py --permute --permute_fn X`) loads the cache and selects
algorithm X to fold into up/gate/down weights before quantization.

Calibration must mirror the rotation config of the eval run (same --rotate_mode,
--rotation_seed, --seed) - otherwise the post-rotation activations will be in a
different basis and the permutation will not be valid.

Typical usage:
    python calibrate_permutation.py --model meta-llama/Llama-2-7b-hf

This writes ./permutation_cache/<model>_b<head_dim>.pt containing all four
algorithms' permutations.
"""

import argparse
import logging
import sys

import torch
import transformers

# fake_quant siblings
import data_utils
import hadamard_utils
import model_utils
import permutation_utils
import quant_utils
import rotation_utils
import utils


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model id or local path. Must match the eval run.",
    )
    p.add_argument("--hf_token", type=str, default=None)

    # Permutation hyperparameters (algorithm choice is made at eval time, not here)
    p.add_argument(
        "--permute_block_size",
        type=int,
        default=-1,
        help="Block size for the down_proj input partitioning. "
        "-1 = head_dim (= hidden_size / num_attention_heads).",
    )
    p.add_argument(
        "--permute_nsamples",
        type=int,
        default=32,
        help="Calibration samples. 32 is plenty for permutation calibration.",
    )
    p.add_argument(
        "--cal_dataset", choices=["wikitext2", "ptb", "c4"], default="wikitext2"
    )
    p.add_argument(
        "--c4_data_dir",
        type=str,
        default=None,
        help="Optional local C4 root containing en/c4-train and en/c4-validation shards.",
    )

    # Rotation config (must match the eval run)
    p.add_argument("--rotate_mode", choices=["hadamard", "random"], default="hadamard")
    p.add_argument(
        "--rotation_seed",
        type=int,
        default=-1,
        help="Reseed before sampling the rotation matrix. -1 = use --seed.",
    )
    p.add_argument("--seed", type=int, default=0)

    p.add_argument(
        "--optimized_rotation_path",
        type=str,
        default=None,
        help="If provided, fold trained R1/R2 instead of random Hadamard "
        "before calibrating P. Use the same R.bin you will pass to main.py.",
    )

    # Output
    p.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Output .pt path. Default: " "permutation_cache/<model_safe>_b<block>.pt",
    )
    return p.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    transformers.set_seed(args.seed)

    logging.info(f"[calib] model      : {args.model}")
    logging.info(f"[calib] nsamples   : {args.permute_nsamples}")
    logging.info(f"[calib] cal_dataset: {args.cal_dataset}")
    logging.info(f"[calib] rotate_mode: {args.rotate_mode}")
    logging.info(f"[calib] seed       : {args.seed}")

    # ---- 1. Load the model ----
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()
    # Leave on cpu — rotation streams weights through cuda per-tensor and the
    # calibration forward is layer-by-layer. Eager full-model .to(cuda) OOMs
    # 70B on a single 96GB H20.

    # ---- 2. Apply the SAME rotation that main.py would ----
    # This is critical: P is computed on post-rotation activations.
    rotation_utils.fuse_layer_norms(model)
    if args.rotation_seed >= 0:
        torch.manual_seed(args.rotation_seed)
        torch.cuda.manual_seed_all(args.rotation_seed)
    # The down_proj input is the same for any exact down_proj rotation, but the
    # calibration forward must stay function-preserving. Use QuaRot's full
    # Hadamard when its transform size is supported; otherwise (e.g. Qwen3-4B,
    # d=9728) fold + apply the block Hadamard of the permutation block size.
    try:
        hadamard_utils.get_hadK(model.config.intermediate_size)
        args.calib_rotation_block_size = None
    except AssertionError:
        args.calib_rotation_block_size = (
            args.permute_block_size
            if args.permute_block_size > 0
            else model_utils.get_head_dim(model.config)
        )
        logging.info(
            "[calib] full Hadamard unsupported for d=%d; calibrating with block "
            "Hadamard b=%d (exact, no quantization)",
            model.config.intermediate_size,
            args.calib_rotation_block_size,
        )
    rot_args = argparse.Namespace(
        rotate_mode=args.rotate_mode,
        tbs=args.calib_rotation_block_size is not None,
        tbs_block_size=args.calib_rotation_block_size or -1,
        permute=False,
        optimized_rotation_path=args.optimized_rotation_path,
    )
    rotation_utils.rotate_model(model, rot_args)
    utils.cleanup_memory(verbos=True)

    # ---- 3. Wrap linears with ActQuantWrapper so layer.mlp.down_proj is the wrapper.
    # We hook *before* the wrapper's forward, so this only changes the access path
    # not the captured tensor.
    quant_utils.add_actquant(model)

    # ---- 4. Calibration loader ----
    cal_loader = data_utils.get_loaders(
        args.cal_dataset,
        nsamples=args.permute_nsamples,
        seed=args.seed,
        model=args.model,
        seqlen=model.seqlen,
        hf_token=args.hf_token,
        eval_mode=False,
        c4_data_dir=args.c4_data_dir,
    )

    # ---- 5. Run the calibration pass and compute permutations for ALL algorithms ----
    permutations, block_size = permutation_utils.calibrate(
        model, cal_loader, utils.DEV, args
    )

    # ---- 6. Save ----
    save_path = args.save_path or permutation_utils.default_cache_path(
        args.model, block_size
    )
    meta = {
        "model": args.model,
        "algorithms": sorted(permutations.keys()),
        "block_size": block_size,
        "cal_dataset": args.cal_dataset,
        "permute_nsamples": args.permute_nsamples,
        "seed": args.seed,
        "rotate_mode": args.rotate_mode,
        "rotation_seed": args.rotation_seed,
        "calib_rotation_block_size": args.calib_rotation_block_size,
        "o_proj_online_partial_had": args.optimized_rotation_path is None,
    }
    permutation_utils.save(save_path, permutations, meta)
    logging.info(f"[calib] done. -> {save_path}")


if __name__ == "__main__":
    main()
