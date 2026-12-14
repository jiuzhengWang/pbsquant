import argparse
import pprint
import torch
import random
import numpy as np
import os
from datetime import datetime
import logging


from accelerate import dispatch_model, infer_auto_device_map
from accelerate.utils import get_balanced_memory

supported_models = [
    "meta-llama/Llama-2-7b-hf",
    "meta-llama/Llama-2-13b-hf",
    "meta-llama/Llama-2-70b-hf",
    "meta-llama/Meta-Llama-3-8B",
    "meta-llama/Meta-Llama-3-70B",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-14B",
    "Qwen/Qwen2.5-32B",
    "Qwen/Qwen2.5-72B",
    "facebook/opt-125m",
]
supported_datasets = ["wikitext2", "ptb", "c4"]

# These flags disable using TensorFloat-32 tensor cores (to avoid numerical issues)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def llama_down_proj_groupsize(model, groupsize):
    assert groupsize > 1, "groupsize should be greater than 1!"

    if model.config.intermediate_size % groupsize == 0:
        logging.info(f"(Act.) Groupsiz = Down_proj Groupsize: {groupsize}")
        return groupsize

    group_num = int(model.config.hidden_size / groupsize)
    assert (
        groupsize * group_num == model.config.hidden_size
    ), "Invalid groupsize for llama!"

    down_proj_groupsize = model.config.intermediate_size // group_num
    assert (
        down_proj_groupsize * group_num == model.config.intermediate_size
    ), "Invalid groupsize for down_proj!"
    logging.info(
        f"(Act.) Groupsize: {groupsize}, Down_proj Groupsize: {down_proj_groupsize}"
    )
    return down_proj_groupsize


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    random.seed(seed)


# Dump the log both to console and a log file.
def config_logging(log_file, level=logging.INFO):
    class LogFormatter(logging.Formatter):
        def format(self, record):
            if record.levelno == logging.INFO:
                self._style._fmt = "%(message)s"
            else:
                self._style._fmt = "%(levelname)s: %(message)s"
            return super().format(record)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(LogFormatter())

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(LogFormatter())

    logging.basicConfig(level=level, handlers=[console_handler, file_handler])


def parser_gen():
    parser = argparse.ArgumentParser()

    # General Arguments
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help=f"Model to load (HF model ID or local path). Built-in: {supported_models}",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random Seed for HuggingFace and PyTorch"
    )
    parser.add_argument(
        "--eval_dataset",
        type=str,
        default="wikitext2",
        help="Dataset for Evaluation (default: wikitext2)",
        choices=supported_datasets,
    )
    parser.add_argument(
        "--eval_datasets",
        type=str,
        nargs="+",
        default=None,
        choices=supported_datasets,
        help="Evaluate PPL on several datasets in one run (overrides --eval_dataset).",
    )
    parser.add_argument(
        "--skip_ppl",
        action="store_true",
        default=False,
        help="Skip PPL evaluation (e.g. lm-eval-only jobs).",
    )
    parser.add_argument(
        "--results_json",
        type=str,
        default=None,
        help="Write args, provenance, PPL and lm-eval metrics to this JSON file.",
    )
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument(
        "--bsz", type=int, default=32, help="Batch-size for PPL evaluation (default:32)"
    )

    # Rotation Arguments
    parser.add_argument(
        "--rotate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="""Rotate the moodel. This will include online rotation for down-projection and
                        out-projection. Note that this does not apply rotation to the K/Q and they will be rotated
                        if we want to quantize the Keys""",
    )
    parser.add_argument(
        "--rotate_mode", type=str, default="hadamard", choices=["hadamard", "random"]
    )
    parser.add_argument(
        "--rotation_seed",
        type=int,
        default=-1,
        help="Random Seed for generating random matrix!!",
    )
    parser.add_argument(
        "--fp32_had",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply Hadamard rotation in FP32 (default: False)",
    )
    parser.add_argument(
        "--optimized_rotation_path",
        type=str,
        default=None,
        help="Path to a SpinQuant rotations file (R.bin with R1/R2). "
        "When set, replaces the random Hadamard Q with the trained R1 and "
        "replaces V/O Hadamard with head-wise R2 (disables o_proj online_partial_had).",
    )

    # TBS (Token-Block-Size) Arguments
    parser.add_argument(
        "--tbs",
        action="store_true",
        default=False,
        help="Enable per-block quantization after block-wise Hadamard rotation. "
        "Quantizes per block (not per-token) and dequantizes per block during GEMM. "
        "Affects down_proj only.",
    )
    parser.add_argument(
        "--tbs_block_size",
        type=int,
        default=-1,
        help="Block size for down_proj under TBS. If -1, infer from head_dim (hidden_size // num_heads).",
    )
    parser.add_argument(
        "--tbs_intratio",
        action="store_true",
        default=False,
        help="Use INT ratio + per-token global correction instead of FP per-(token,block) scale "
        "inside TBS. Mathematically equivalent to TBS but maps to a kernel mainloop with "
        "integer dequant (INT32 accumulator + IMAD), avoiding FP32 ops in the K-loop. "
        "Requires --tbs.",
    )
    parser.add_argument(
        "--tbs_ratio_max",
        type=int,
        default=1023,
        help="Maximum INT ratio value (amplifier). 1023=10bit (default, INT32 acc safe). "
        "Smaller=safer overflow margin, lower precision.",
    )
    parser.add_argument(
        "--naive_block",
        action="store_true",
        default=False,
        help="Use identity-permutation block Hadamard + per-token activation scale at down_proj.",
    )
    parser.add_argument(
        "--naive_block_size",
        type=int,
        default=-1,
        help="Block size for --naive_block. If -1, infer from head_dim.",
    )

    # Calibrated Permutation Arguments (MixQuant / DuQuant style at down_proj input)
    parser.add_argument(
        "--permute",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable calibrated channel permutation at down_proj input. "
        "Pipeline: load pre-computed P from cache + fold P into "
        "up/gate/down weights + block Hadamard online + per-token quant. "
        "Requires running calibrate_permutation.py first.",
    )
    parser.add_argument(
        "--permute_fn",
        choices=["massdiff", "zigzag", "absmax", "random"],
        default="massdiff",
        help="Permutation algorithm. massdiff = MixQuant (default), "
        "zigzag = DuQuant, absmax/random = baselines.",
    )
    parser.add_argument(
        "--permute_block_size",
        type=int,
        default=-1,
        help="Block size for the online Hadamard at down_proj. -1 = head_dim. "
        "Must match the cached permutation's block_size.",
    )
    parser.add_argument(
        "--load_perm_path",
        type=str,
        default=None,
        help="Path to permutation cache .pt. Default: "
        "permutation_cache/<model>_<permute_fn>_b<block>.pt",
    )

    # Activation Quantization Arguments
    parser.add_argument(
        "--a_bits",
        type=int,
        default=16,
        help="""Number of bits for inputs of the Linear layers. This will be
                        for all the linear layers in the model (including down-projection and out-projection)""",
    )
    parser.add_argument(
        "--a_groupsize",
        type=int,
        default=-1,
        help="Groupsize for activation quantization. Note that this should be the same as w_groupsize",
    )
    parser.add_argument(
        "--down_proj_a_groupsize",
        type=int,
        default=-1,
        help="Independent activation group size for down_proj on the full-Hadamard path. "
        "Use 128 for full-vector rotation + per-(token, block) scaling; -1 keeps per-token scaling.",
    )
    parser.add_argument(
        "--a_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric Activation quantization (default: False)",
    )
    parser.add_argument(
        "--a_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for activation quantization. new_max = max * clip_ratio",
    )

    # Weight Quantization Arguments
    parser.add_argument(
        "--w_bits",
        type=int,
        default=16,
        help="Number of bits for weights of the Linear layers",
    )
    parser.add_argument(
        "--w_groupsize",
        type=int,
        default=-1,
        help="Groupsize for weight quantization. Note that this should be the same as a_groupsize",
    )
    parser.add_argument(
        "--w_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric weight quantization (default: False)",
    )
    parser.add_argument(
        "--w_rtn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quantize the weights using RtN. If the w_bits < 16 and this flag is not set, we use GPTQ",
    )
    parser.add_argument(
        "--w_clip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="""Clipping the weight quantization!
                        We do not support arguments for clipping and we find the best clip ratio during the weight quantization""",
    )
    parser.add_argument(
        "--nsamples",
        type=int,
        default=128,
        help="Number of calibration data samples for GPTQ.",
    )
    parser.add_argument(
        "--cal_dataset",
        type=str,
        default="wikitext2",
        help="calibration data samples for GPTQ.",
        choices=supported_datasets,
    )
    parser.add_argument(
        "--c4_data_dir",
        type=str,
        default=None,
        help="Optional local C4 root containing en/c4-train and en/c4-validation shards.",
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
    parser.add_argument(
        "--act_order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="act-order in GPTQ",
    )

    # General Quantization Arguments
    parser.add_argument(
        "--int8_down_proj",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use INT8 for Down Projection! If this set, both weights and activations of this layer will be in INT8",
    )

    # KV-Cache Quantization Arguments
    parser.add_argument(
        "--v_bits",
        type=int,
        default=16,
        help="""Number of bits for V-cache quantization.
                        Note that quantizing the V-cache does not need any other rotation""",
    )
    parser.add_argument("--v_groupsize", type=int, default=-1)
    parser.add_argument(
        "--v_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric V-cache quantization",
    )
    parser.add_argument(
        "--v_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for v-cache quantization. new_max = max * clip_ratio",
    )

    parser.add_argument(
        "--k_bits",
        type=int,
        default=16,
        help="""Number of bits for K-cache quantization.
                        Note that quantizing the K-cache needs another rotation for the keys/queries""",
    )
    parser.add_argument("--k_groupsize", type=int, default=-1)
    parser.add_argument(
        "--k_asym",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="ASymmetric K-cache quantization",
    )
    parser.add_argument(
        "--k_pre_rope",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pre-RoPE quantization for K-cache (not Supported yet!)",
    )
    parser.add_argument(
        "--k_clip_ratio",
        type=float,
        default=1.0,
        help="Clip ratio for k-cache quantization. new_max = max * clip_ratio",
    )

    # Save/Load Quantized Model Arguments
    parser.add_argument(
        "--load_qmodel_path",
        type=str,
        default=None,
        help="Load the quantized model from the specified path!",
    )
    parser.add_argument(
        "--save_qmodel_path",
        type=str,
        default=None,
        help="Save the quantized model to the specified path!",
    )

    # WandB Arguments
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb_id", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)

    # Experiments Arguments
    parser.add_argument(
        "--save_name",
        type=str,
        default=None,
        help="The path to save experiment data, "
        "including quantized models, dumped layer inputs, etc. The data will be saved in experiments/[model]/save_name. Default: [datetime].",
    )
    parser.add_argument(
        "--capture_layer_io",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Capture the input and output of the specified decoder layer and dump into a file",
    )
    parser.add_argument(
        "--layer_idx", type=int, default=10, help="Which decoder layer to capture"
    )

    # LM Eval Arguments
    parser.add_argument(
        "--lm_eval", action="store_true", help="Evaluate the model on LM Eval tasks."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "piqa",
            "hellaswag",
            "arc_easy",
            "arc_challenge",
            "winogrande",
            "lambada",
        ],
    )
    parser.add_argument(
        "--lm_eval_batch_size",
        type=int,
        default=128,
        help="Batch size for evaluating with lm eval harness.",
    )
    parser.add_argument(
        "--lm_eval_limit",
        type=float,
        default=None,
        help="lm-eval per-task example limit (smoke tests only; never for reported numbers).",
    )
    parser.add_argument(
        "--distribute",
        action="store_true",
        help="Distribute the model on multiple GPUs for evaluation.",
    )

    args = parser.parse_args()
    if args.eval_datasets is None:
        args.eval_datasets = [args.eval_dataset]
    if args.lm_eval:
        from lm_eval import utils as lm_eval_utils
        from lm_eval.tasks import TaskManager

        all_tasks = TaskManager().all_tasks
        for task in args.tasks:
            if not lm_eval_utils.pattern_match([task], all_tasks):
                raise ValueError(f"Invalid task: {task}")

    # quant_type = f'w{args.w_bits}a{args.a_bits}_{args.rotate_mode}'
    if args.save_name is None:
        args.save_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name_safe = args.model.replace("/", "_").lstrip("_")
    setattr(
        args,
        "save_path",
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "experiments",
            model_name_safe,
            args.save_name,
        ),
    )
    os.makedirs(args.save_path, exist_ok=True)

    config_logging(os.path.join(args.save_path, f"{args.save_name}.log"))

    assert (
        args.a_groupsize == args.w_groupsize
    ), "a_groupsize should be the same as w_groupsize!"
    assert args.k_pre_rope == False, "Pre-RoPE quantization is not supported yet!"
    if args.down_proj_a_groupsize != -1:
        assert args.down_proj_a_groupsize > 0, (
            "--down_proj_a_groupsize must be positive or -1"
        )
        assert args.rotate, "--down_proj_a_groupsize requires --rotate"
        assert not args.tbs and not args.naive_block and not args.permute, (
            "--down_proj_a_groupsize is only valid on the full-Hadamard path "
            "without --tbs, --naive_block or --permute"
        )
    if args.naive_block:
        assert args.rotate, "--naive_block requires --rotate"
        assert not args.tbs and not args.permute, (
            "--naive_block cannot be combined with --tbs or --permute"
        )
    if args.permute:
        assert (
            args.rotate
        ), "--permute requires --rotate (it operates on post-rotation activations)."
    if args.optimized_rotation_path:
        assert args.rotate, "--optimized_rotation_path requires --rotate"

    if args.model == "facebook/opt-125m" or args.model == "facebook/opt-1.3b":
        logging.warning("Warning: OPT-125M/1.3B is only for debugging purposes!!")

    if args.wandb:
        assert (
            args.wandb_id is not None and args.wandb_project is not None
        ), "WandB ID/project is not provided!"

    logging.info("Arguments: ")
    logging.info(pprint.pformat(vars(args)))
    logging.info("--" * 30)
    return args


def cleanup_memory(verbos=True) -> None:
    """Run GC and clear GPU memory."""
    import gc
    import inspect

    caller_name = ""
    try:
        caller_name = f" (from {inspect.stack()[1].function})"
    except (ValueError, KeyError):
        pass

    def total_reserved_mem() -> int:
        return sum(
            torch.cuda.memory_reserved(device=i)
            for i in range(torch.cuda.device_count())
        )

    memory_before = total_reserved_mem()

    # gc.collect and empty cache are necessary to clean up GPU memory if the model was distributed
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        memory_after = total_reserved_mem()
        if verbos:
            logging.info(
                f"GPU memory{caller_name}: {memory_before / (1024 ** 3):.2f} -> {memory_after / (1024 ** 3):.2f} GB"
                f" ({(memory_after - memory_before) / (1024 ** 3):.2f} GB)"
            )


def distribute_model(model) -> None:
    """Distribute the model across available GPUs. NB: only implemented for Llama-2."""
    no_split_module_classes = ["LlamaDecoderLayer"]
    max_memory = get_balanced_memory(
        model,
        no_split_module_classes=no_split_module_classes,
    )

    device_map = infer_auto_device_map(
        model, max_memory=max_memory, no_split_module_classes=no_split_module_classes
    )

    dispatch_model(
        model,
        device_map=device_map,
        offload_buffers=True,
        offload_dir="offload",
        state_dict=model.state_dict(),
    )

    cleanup_memory()
