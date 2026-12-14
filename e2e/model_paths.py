"""Single source of truth for the end-to-end benchmark model / checkpoint paths.

The paper's end-to-end experiments use the Instruct variants of
Llama-3.1-8B and Mistral-7B-v0.3 (latency/memory only depend on the
architecture, not on the weight values).

Every path can be overridden with an environment variable, so that the
benchmarks run unchanged on another machine:

    E2E_LLAMA_FP16      FP16 Llama-3.1-8B-Instruct (local dir or HF hub id)
    E2E_MISTRAL_FP16    FP16 Mistral-7B-Instruct-v0.3 (local dir or HF hub id)
    E2E_LLAMA_CKPT      dir holding the quantized {tbs,quarot}/ checkpoints
    E2E_MISTRAL_CKPT    dir holding the quantized {tbs,quarot}/ checkpoints

If an env var is unset, the first existing local candidate is used,
otherwise the HF hub id.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick(env: str, candidates: list[str | Path], fallback: str) -> str:
    value = os.environ.get(env)
    if value:
        return value
    for cand in candidates:
        if Path(cand).exists():
            return str(cand)
    return fallback


LLAMA_FP16 = _pick(
    "E2E_LLAMA_FP16",
    [REPO_ROOT / "models/Meta-Llama-3.1-8B-Instruct"],
    "meta-llama/Llama-3.1-8B-Instruct",
)
MISTRAL_FP16 = _pick(
    "E2E_MISTRAL_FP16",
    [REPO_ROOT / "models/Mistral-7B-Instruct-v0.3"],
    "mistralai/Mistral-7B-Instruct-v0.3",
)

# Quantized (real INT4) checkpoints produced by e2e/quantize_llama_checkpoint.py;
# each dir contains tbs/ (PBS-int) and quarot/ subdirectories.
LLAMA_CKPT = os.environ.get(
    "E2E_LLAMA_CKPT", str(REPO_ROOT / "ckpts/e2e/llama31_8b_instruct")
)
MISTRAL_CKPT = os.environ.get(
    "E2E_MISTRAL_CKPT", str(REPO_ROOT / "ckpts/e2e/mistral_7b_instruct_v03")
)

E2E_MODELS = [
    {
        "name": "Llama-3.1-8B-Instruct",
        "fp16_path": LLAMA_FP16,
        "ckpt_dir": LLAMA_CKPT,
    },
    {
        "name": "Mistral-7B-Instruct-v0.3",
        "fp16_path": MISTRAL_FP16,
        "ckpt_dir": MISTRAL_CKPT,
    },
]
