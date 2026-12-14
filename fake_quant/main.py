import os
import logging

import utils
import torch
import model_utils
import data_utils
import transformers
import quant_utils
import rotation_utils
import gptq_utils
import eval_utils
import hadamard_utils
import permutation_utils
import results_utils


def main():
    args = utils.parser_gen()
    if args.wandb:
        import wandb

        wandb.init(project=args.wandb_project, entity=args.wandb_id)
        wandb.config.update(args)

    recorder = results_utils.ResultsRecorder(args.results_json, args)

    transformers.set_seed(args.seed)
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()
    # Leave the model on cpu — rotate / gptq_fwrd / rtn_fwrd / evaluator each
    # stream weights or whole layers through cuda one at a time and move them
    # back to cpu, so eager full-model .to(cuda) is unnecessary. For 70B
    # (~140GB bf16) it OOMs a single 96GB H20.

    # Rotate the weights
    if args.rotate:
        if args.load_qmodel_path:
            # Weight-level layernorm fusion + rotation + (optional) permutation
            # are all baked into the dumped state. Only the architecture changes
            # (RMSNorm -> RMSN swap, then ActQuantWrapper) need to run so that
            # load_state_dict's keys and shapes line up with the runtime model.
            rotation_utils.replace_layernorms_only(model)
        else:
            rotation_utils.fuse_layer_norms(model)
            rotation_utils.rotate_model(model, args)
        utils.cleanup_memory(verbos=True)

        # Load and fold pre-computed permutations BEFORE add_actquant so the fold
        # operates on plain nn.Linear weights. The cache (one .pt per model+block_size)
        # contains all 4 algorithms; we select args.permute_fn from it.
        if args.permute and not args.load_qmodel_path:
            permute_block_size = (
                args.permute_block_size
                if args.permute_block_size > 0
                else model_utils.get_head_dim(model.config)
            )
            cache_path = args.load_perm_path or permutation_utils.default_cache_path(
                args.model, permute_block_size
            )
            if not os.path.exists(cache_path):
                raise FileNotFoundError(
                    f"Permutation cache not found: {cache_path}\n"
                    f"Run: python calibrate_permutation.py --model {args.model}"
                )
            meta, all_perms = permutation_utils.load(cache_path)
            if meta.get("block_size") != permute_block_size:
                raise AssertionError(
                    f'Cached block_size={meta.get("block_size")} != '
                    f"requested {permute_block_size}"
                )
            if args.permute_fn not in all_perms:
                raise KeyError(
                    f"Cache {cache_path} does not contain algorithm "
                    f'"{args.permute_fn}". Available: {sorted(all_perms.keys())}'
                )
            permutation_utils.apply_permutations(model, all_perms[args.permute_fn])
            # Order matters: now that P has been folded into down_proj's input
            # cols (and up/gate's output rows), fold the online block H's inverse
            # into down_proj's input dim. Final transform:
            #     W_down = Q.T @ W_orig @ P @ H_block
            # which exactly cancels the online block H applied to permuted activations.
            model_type = model_utils.model_type_extractor(model)
            for layer in model_utils.get_layers(model):
                rotation_utils.apply_block_had_to_mlp_output(
                    layer, model_type, permute_block_size
                )
            logging.info(
                f"Applied {args.permute_fn} permutations from {cache_path}; "
                f"folded H_block (size={permute_block_size}) into down_proj."
            )

        quant_utils.add_actquant(model)  # Add Activation Wrapper to the model
        qlayers = quant_utils.find_qlayers(model)
        head_dim = model_utils.get_head_dim(model.config)
        for name in qlayers:
            if "down_proj" in name:
                if args.tbs:
                    # TBS: block-wise Hadamard + per-block quant (no double-decomposition)
                    block_size = (
                        args.tbs_block_size if args.tbs_block_size > 0 else head_dim
                    )
                    assert (
                        model.config.intermediate_size % block_size == 0
                    ), f"intermediate_size {model.config.intermediate_size} must be divisible by block_size {block_size}"
                    qlayers[name].use_block_quant = True
                    qlayers[name].block_size = block_size
                    qlayers[name].tbs_intratio = args.tbs_intratio
                    qlayers[name].tbs_ratio_max = args.tbs_ratio_max
                elif args.naive_block:
                    block_size = (
                        args.naive_block_size
                        if args.naive_block_size > 0
                        else head_dim
                    )
                    assert (
                        model.config.intermediate_size % block_size == 0
                    ), f"intermediate_size {model.config.intermediate_size} must be divisible by block_size {block_size}"
                    qlayers[name].use_perm_block_rotation = True
                    qlayers[name].block_size = block_size
                elif args.permute:
                    # Permute: block-wise Hadamard + per-token quant + standard GEMM.
                    # P has been folded into up/gate/down above; here we just pick the
                    # forward path that does the online block H.
                    block_size = (
                        args.permute_block_size
                        if args.permute_block_size > 0
                        else head_dim
                    )
                    assert (
                        model.config.intermediate_size % block_size == 0
                    ), f"intermediate_size {model.config.intermediate_size} must be divisible by block_size {block_size}"
                    qlayers[name].use_perm_block_rotation = True
                    qlayers[name].block_size = block_size
                else:
                    had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
                    qlayers[name].online_full_had = True
                    qlayers[name].had_K = had_K
                    qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had
            if "o_proj" in name:
                if args.optimized_rotation_path:
                    # SpinQuant mode: R2 is folded head-wise into o_proj input;
                    # no need for the (H_{n_h} ⊗ I) online partial Hadamard.
                    qlayers[name].online_partial_had = False
                else:
                    # QuaRot baseline (and shared pipeline for PBS/Naive/Permute):
                    # full-hidden Hadamard offline + (H_{n_h} ⊗ I) online, matching e2e/.
                    qlayers[name].online_partial_had = True
                    qlayers[name].had_dim = head_dim
                    qlayers[name].fp32_had = args.fp32_had
                    had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
                    qlayers[name].had_K = had_K
                    qlayers[name].K = K
    else:
        quant_utils.add_actquant(
            model
        )  # Add Activation Wrapper to the model as the rest of the code assumes it is present

    if args.w_bits < 16:
        save_dict = {}
        if args.load_qmodel_path:  # Load Quantized Rotated Model
            assert args.rotate, "Model should be rotated to load a quantized model!"
            assert (
                not args.save_qmodel_path
            ), "Cannot save a quantized model if it is already loaded!"
            print("Load quantized model from ", args.load_qmodel_path)
            # weights_only=False because the dumped state_dict embeds custom
            # WeightQuantizer/ActQuantizer instances; PyTorch 2.6+ defaults to
            # True and would refuse to unpickle them.
            save_dict = torch.load(args.load_qmodel_path, weights_only=False)
            model.load_state_dict(save_dict["model"])

        elif not args.w_rtn:  # GPTQ Weight Quantization
            assert any(
                x in args.model.lower() for x in ["llama", "qwen", "mistral"]
            ), "Only llama/qwen/mistral are supported for GPTQ!"

            trainloader = data_utils.get_loaders(
                args.cal_dataset,
                nsamples=args.nsamples,
                seed=args.seed,
                model=args.model,
                seqlen=model.seqlen,
                eval_mode=False,
                c4_data_dir=args.c4_data_dir,
            )
            quantizers = gptq_utils.gptq_fwrd(model, trainloader, utils.DEV, args)
            save_dict["w_quantizers"] = quantizers
        else:  # RTN Weight Quantization
            quantizers = gptq_utils.rtn_fwrd(model, utils.DEV, args)
            save_dict["w_quantizers"] = quantizers

        if args.save_qmodel_path:
            save_dict["model"] = model.state_dict()
            torch.save(save_dict, args.save_qmodel_path)

    # Add Input Quantization
    if args.a_bits < 16 or args.v_bits < 16:
        qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
        down_proj_groupsize = -1
        if args.down_proj_a_groupsize > 0:
            assert model.config.intermediate_size % args.down_proj_a_groupsize == 0, (
                f"intermediate_size {model.config.intermediate_size} must be divisible by "
                f"down_proj_a_groupsize {args.down_proj_a_groupsize}"
            )
            down_proj_groupsize = args.down_proj_a_groupsize
            logging.info(
                "Down_proj full-Hadamard activation group size: %d",
                down_proj_groupsize,
            )
        elif args.a_groupsize > 0 and any(
            x in args.model.lower() for x in ["llama", "qwen", "mistral"]
        ):
            down_proj_groupsize = utils.llama_down_proj_groupsize(
                model, args.a_groupsize
            )

        for name in qlayers:
            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            layer_a_sym = not (args.a_asym)
            layer_a_clip = args.a_clip_ratio

            if "v_proj" in name and args.v_bits < 16:  # Set the v_proj precision
                qlayers[name].out_quantizer.configure(
                    bits=args.v_bits,
                    groupsize=args.v_groupsize,
                    sym=not (args.v_asym),
                    clip_ratio=args.v_clip_ratio,
                )

            if "lm_head" in name:  # Skip lm_head quantization
                layer_input_bits = 16

            if "down_proj" in name:  # Set the down_proj precision
                if args.int8_down_proj:
                    layer_input_bits = 8
                layer_groupsize = down_proj_groupsize

            qlayers[name].quantizer.configure(
                bits=layer_input_bits,
                groupsize=layer_groupsize,
                sym=layer_a_sym,
                clip_ratio=layer_a_clip,
            )
            if args.tbs and qlayers[name].use_block_quant:
                qlayers[name].block_quantizer.configure(
                    bits=layer_input_bits, sym=layer_a_sym, clip_ratio=layer_a_clip
                )

    if args.k_bits < 16:
        if args.k_pre_rope:
            raise NotImplementedError("Pre-RoPE quantization is not supported yet!")
        else:
            rope_function_name = model_utils.get_rope_function_name(model)
            layers = model_utils.get_layers(model)
            k_quant_config = {
                "k_bits": args.k_bits,
                "k_groupsize": args.k_groupsize,
                "k_sym": not (args.k_asym),
                "k_clip_ratio": args.k_clip_ratio,
                "use_block_quant": args.tbs,
            }
            for layer in layers:
                rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                    layer.self_attn,
                    rope_function_name,
                    config=model.config,
                    **k_quant_config,
                )

    recorder.set("status", "quantized")

    # Evaluating on dataset(s)
    if not args.skip_ppl:
        for eval_dataset in args.eval_datasets:
            args.eval_dataset = eval_dataset  # evaluator logs args.eval_dataset
            testloader = data_utils.get_loaders(
                eval_dataset,
                seed=args.seed,
                model=args.model,
                seqlen=model.seqlen,
                hf_token=args.hf_token,
                eval_mode=True,
                c4_data_dir=args.c4_data_dir,
            )

            dataset_ppl = eval_utils.evaluator(model, testloader, utils.DEV, args)
            recorder.add_ppl(eval_dataset, dataset_ppl)
            if args.wandb:
                wandb.log({"ppl/{}".format(eval_dataset.upper()): dataset_ppl})

    if not args.lm_eval:
        recorder.finish()
        return
    else:
        # Import lm_eval utils
        import lm_eval
        from lm_eval import utils as lm_eval_utils
        from lm_eval.tasks import TaskManager
        from lm_eval.models.huggingface import HFLM

    if args.distribute:
        utils.distribute_model(model)
    else:
        model.to(utils.DEV)

    tokenizer = data_utils.get_tokenizer(args.model, args.hf_token)
    hflm = HFLM(
        pretrained=model, tokenizer=tokenizer, batch_size=args.lm_eval_batch_size
    )

    task_names = lm_eval_utils.pattern_match(args.tasks, TaskManager().all_tasks)
    results = lm_eval.simple_evaluate(
        hflm,
        tasks=task_names,
        batch_size=args.lm_eval_batch_size,
        limit=args.lm_eval_limit,
    )["results"]

    # Headline metric per task: acc_norm if the task defines it, else acc
    # (QuaRot convention). Keep the full metric dict (incl. stderr) as well.
    metric_vals = {
        task: round(result.get("acc_norm,none", result["acc,none"]), 4)
        for task, result in results.items()
    }
    metric_vals["acc_avg"] = round(
        sum(metric_vals.values()) / len(metric_vals.values()), 4
    )
    print(metric_vals)
    logging.info(f"lm-eval metrics: {metric_vals}")
    recorder.set(
        "lm_eval",
        {
            "tasks_requested": list(args.tasks),
            "tasks_resolved": list(task_names),
            "limit": args.lm_eval_limit,
            "batch_size": args.lm_eval_batch_size,
            "headline": metric_vals,
            "headline_metric": {
                task: ("acc_norm" if "acc_norm,none" in r else "acc")
                for task, r in results.items()
            },
            "raw": {
                task: {k: v for k, v in r.items() if isinstance(v, (int, float, str))}
                for task, r in results.items()
            },
        },
    )
    recorder.finish()

    if args.wandb:
        wandb.log(metric_vals)


if __name__ == "__main__":
    main()
