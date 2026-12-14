"""Manual CUDA Graph decode loop, generic for any LlamaForCausalLM-shape model.

Usage:

    from e2e.tests.cuda_graph_decode import cuda_graph_decode

    generated, ms = cuda_graph_decode(
        model, prompt_ids, n_decode=128, max_seq_len=2048,
    )

Why "manual" (instead of ``model.generate(cache_implementation="static",
compile_config=...)``):

* HF's path requires ``torch.compile(mode="reduce-overhead")``, which
  ``fullgraph``-traces the forward and falls back to eager segments when
  it hits custom CUDA ops (our ``quarot._CUDA.matmul`` /
  ``tbsgemm_w4a4_blockint`` / ``tbs_int_quant.quant_pack`` /
  ``fused_sym_quant_pack``). A graph broken into many fragments loses most
  of the launch-overhead savings.
* Manual ``torch.cuda.CUDAGraph()`` capture treats the whole forward as a
  single recordable region — kernel launches go to the capture stream,
  PyTorch's caching allocator routes ``torch.empty`` to a private pool
  that's reused on replay, so our custom kernels work without changes.

Mechanism (for the curious):

    1. Pre-allocate a ``StaticCache`` (fixed shapes across decode steps).
    2. Run ``prefill`` once in eager mode; the cache now holds prompt KV.
    3. Pre-allocate ``input_ids_buf`` [B, 1] and ``cache_pos_buf`` [1] —
       these are the only inputs that change per step. We write into them
       via ``.copy_`` / ``.fill_`` (no new allocations).
    4. Warm up the decode-step path on a *separate* throwaway cache so
       cuBLAS/CUTLASS/etc. do their JIT + heuristic selection BEFORE
       capture (which forbids any of that).
    5. ``with torch.cuda.graph(g)`` around a single decode-step forward.
       The graph records ~770 kernel launches as one replayable unit.
    6. Loop: ``copy_`` next-token + cache_pos into buffers, ``g.replay()``,
       collect the argmax output.
"""

from __future__ import annotations

import torch
from transformers import StaticCache


@torch.inference_mode()
def cuda_graph_decode(
    model,
    prompt_ids: torch.Tensor,
    n_decode: int,
    max_seq_len: int | None = None,
    n_warmup: int = 3,
) -> tuple[torch.Tensor, float]:
    """Run a CUDA-Graph-accelerated greedy decode loop.

    Args:
        model: any LlamaForCausalLM/MistralForCausalLM-shape model. Must accept
            ``past_key_values`` (Cache), ``cache_position`` (LongTensor),
            ``use_cache=True``.
        prompt_ids: [B, prompt_len] LongTensor (already on cuda).
        n_decode: number of new tokens to generate.
        max_seq_len: total cache budget (defaults to prompt_len + n_decode).
        n_warmup: number of warmup decode steps on a throwaway cache (kernel
            JIT + heuristic selection happens here).

    Returns:
        (generated_ids [B, n_decode] LongTensor on cuda,
         decode_total_ms — wall time of the n_decode replays only,
         excluding prefill and warmup).
    """
    bsz, prompt_len = prompt_ids.shape
    assert prompt_ids.device.type == "cuda", "prompt_ids must be cuda"
    device = next(model.parameters()).device
    if max_seq_len is None:
        max_seq_len = prompt_len + n_decode

    # ── 1. Real StaticCache (will be filled by prefill, used by capture) ──
    cache = StaticCache(
        config=model.config,
        max_batch_size=bsz,
        max_cache_len=max_seq_len,
        device=device,
        dtype=torch.float16,
    )

    # ── 2. Prefill (eager — single non-graphed call) ──
    cache_pos_prefill = torch.arange(prompt_len, device=device)
    out = model(
        prompt_ids,
        past_key_values=cache,
        cache_position=cache_pos_prefill,
        use_cache=True,
    )
    next_token = out.logits[:, -1:].argmax(-1).clone()  # [B, 1]
    del out
    torch.cuda.empty_cache()

    # ── 3. Pre-allocated decode-step buffers (static addresses for the graph) ──
    input_ids_buf = torch.empty((bsz, 1), dtype=torch.long, device=device)
    cache_pos_buf = torch.empty((1,), dtype=torch.long, device=device)
    input_ids_buf.copy_(next_token)
    cache_pos_buf.fill_(prompt_len)

    # ── 4. Warmup the decode path on a *separate* cache, so kernel JIT and
    #      cuBLAS/CUTLASS heuristic dispatch finish before graph capture. The
    #      real ``cache`` keeps its prefill state untouched. ──
    warmup_cache = StaticCache(
        config=model.config,
        max_batch_size=bsz,
        max_cache_len=max_seq_len,
        device=device,
        dtype=torch.float16,
    )
    warmup_input = input_ids_buf.clone()
    warmup_pos = torch.zeros(1, dtype=torch.long, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for step in range(n_warmup):
            warmup_pos.fill_(step)
            warmup_out = model(
                warmup_input,
                past_key_values=warmup_cache,
                cache_position=warmup_pos,
                use_cache=True,
            )
            del warmup_out
    torch.cuda.current_stream().wait_stream(s)
    del warmup_cache, warmup_input, warmup_pos
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # ── 5. Capture one decode step ──
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured_logits = model(
            input_ids_buf,
            past_key_values=cache,
            cache_position=cache_pos_buf,
            use_cache=True,
        ).logits
        captured_next = captured_logits[:, -1:].argmax(-1)  # [B, 1]

    # ── 6. Replay loop ──
    generated = torch.empty((bsz, n_decode), dtype=torch.long, device=device)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start_evt.record()
    for step in range(n_decode):
        # input_ids_buf already has the token for THIS step
        # (initially next_token from prefill; on subsequent iterations,
        # we copy from captured_next at the end of the previous step).
        # cache_pos_buf likewise.
        g.replay()
        # captured_next is now the new token; record into ``generated``
        # and feed it back as the next input.
        generated[:, step : step + 1].copy_(captured_next)
        input_ids_buf.copy_(captured_next)
        cache_pos_buf.fill_(prompt_len + step + 1)
    end_evt.record()
    torch.cuda.synchronize()

    return generated, start_evt.elapsed_time(end_evt)


@torch.inference_mode()
def eager_decode(
    model,
    prompt_ids: torch.Tensor,
    n_decode: int,
    max_seq_len: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Reference (no graph) decode for A/B comparison.

    Same StaticCache + tight forward loop as the graph path, but without
    capturing — i.e., every step pays the per-launch driver/Python overhead.
    """
    bsz, prompt_len = prompt_ids.shape
    device = next(model.parameters()).device
    if max_seq_len is None:
        max_seq_len = prompt_len + n_decode

    cache = StaticCache(
        config=model.config,
        max_batch_size=bsz,
        max_cache_len=max_seq_len,
        device=device,
        dtype=torch.float16,
    )

    cache_pos_prefill = torch.arange(prompt_len, device=device)
    out = model(
        prompt_ids,
        past_key_values=cache,
        cache_position=cache_pos_prefill,
        use_cache=True,
    )
    next_token = out.logits[:, -1:].argmax(-1)

    cache_pos = torch.zeros(1, dtype=torch.long, device=device)
    generated = torch.empty((bsz, n_decode), dtype=torch.long, device=device)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_evt.record()
    for step in range(n_decode):
        cache_pos.fill_(prompt_len + step)
        out = model(
            next_token,
            past_key_values=cache,
            cache_position=cache_pos,
            use_cache=True,
        )
        next_token = out.logits[:, -1:].argmax(-1)
        generated[:, step : step + 1].copy_(next_token)
    end_evt.record()
    torch.cuda.synchronize()

    return generated, start_evt.elapsed_time(end_evt)
