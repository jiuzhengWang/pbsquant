"""Loaders for WikiText2 / C4 diagnostic tokens.

Bypasses fake_quant.data_utils because it forces use_fast=False (Llama-3
has no sentencepiece tokenizer.model — fast tokenizer is the only option).

Uses local parquet / json.gz files if present (or pointed to by WIKITEXT2_PATH /
C4_DATA_DIR), and otherwise falls back automatically to HuggingFace ``datasets``.
"""

import gzip
import json
import os
from typing import List

import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WIKITEXT2_PATH = os.environ.get(
    "WIKITEXT2_PATH",
    os.path.join(REPO_ROOT, "data", "wikitext-2-raw-v1", "test-00000-of-00001.parquet"),
)
C4_PATH = os.environ.get(
    "C4_VALIDATION_PATH",
    os.path.join(
        os.environ.get("C4_DATA_DIR", os.path.join(REPO_ROOT, "data")),
        "en",
        "c4-validation.00000-of-00008.json.gz",
    ),
)


def _read_wikitext2_texts() -> List[str]:
    """Return the list of WikiText2 test-split texts (local parquet or HF datasets)."""
    if os.path.exists(WIKITEXT2_PATH):
        import pyarrow.parquet as pq

        table = pq.read_table(WIKITEXT2_PATH)
        return table.column("text").to_pylist()
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return list(ds["text"])


def _read_c4_texts(target_chars: int) -> List[str]:
    """Stream C4 validation texts until enough chars are read.
    target_chars is a soft budget; we slightly overshoot for safety."""
    texts: List[str] = []
    total = 0
    if os.path.exists(C4_PATH):
        with gzip.open(C4_PATH, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                t = rec["text"]
                texts.append(t)
                total += len(t)
                if total >= target_chars:
                    break
        return texts
    from datasets import load_dataset

    ds = load_dataset(
        "allenai/c4",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
        streaming=True,
    )
    for rec in ds:
        t = rec["text"]
        texts.append(t)
        total += len(t)
        if total >= target_chars:
            break
    return texts


def load_wikitext2_tokens(tokenizer, _total_tokens_min: int = 0) -> torch.Tensor:
    """Load all WikiText2 test tokens. The split is small (~280K tokens) so we
    just take everything; `_total_tokens_min` is informational only.
    """
    texts = _read_wikitext2_texts()
    full = "\n\n".join(texts)
    enc = tokenizer(full, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"][0]


def load_c4_tokens(tokenizer, total_tokens_min: int) -> torch.Tensor:
    """Load enough C4 validation tokens to cover total_tokens_min.
    We assume ~5 chars / token on average; read with a generous safety margin.
    """
    target_chars = max(1_000_000, total_tokens_min * 8)
    texts = _read_c4_texts(target_chars)
    full = " ".join(texts)
    enc = tokenizer(full, return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"][0]
    # If we still don't have enough, read more (rare with the 8x multiplier).
    while ids.numel() < total_tokens_min:
        target_chars *= 2
        texts = _read_c4_texts(target_chars)
        full = " ".join(texts)
        enc = tokenizer(full, return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"][0]
    return ids


def sample_windows(
    tokens: torch.Tensor,
    n: int,
    seqlen: int,
    seed: int = 0,
) -> torch.Tensor:
    """Sample `n` random windows of length `seqlen` from a 1D token stream.

    Uses a torch.Generator for determinism. Allows rare overlap (collisions
    are negligible at our N over millions of tokens).
    """
    assert tokens.dim() == 1
    total = tokens.numel()
    assert total >= seqlen, f"stream too short: {total} < seqlen {seqlen}"
    g = torch.Generator()
    g.manual_seed(seed)
    starts = torch.randint(0, total - seqlen + 1, (n,), generator=g)
    out = torch.stack([tokens[s : s + seqlen] for s in starts.tolist()], dim=0)
    return out


def load_calibration_windows(
    tokenizer,
    dataset: str,
    nsamples: int,
    seqlen: int,
    seed: int = 0,
) -> torch.Tensor:
    """One-call entry: returns [nsamples, seqlen] long tensor."""
    target = nsamples * seqlen + seqlen  # need >= nsamples*seqlen + buffer
    if dataset == "wikitext2":
        tokens = load_wikitext2_tokens(tokenizer, target)
    elif dataset == "c4":
        tokens = load_c4_tokens(tokenizer, target)
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    return sample_windows(tokens, nsamples, seqlen, seed=seed)


if __name__ == "__main__":
    # Dry-run sanity check.
    import argparse

    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="meta-llama/Llama-3.1-8B",
    )
    parser.add_argument("--dataset", choices=["wikitext2", "c4"], required=True)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument("--seqlen", type=int, default=2048)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"Tokenizer loaded: {tok.__class__.__name__} (fast={tok.is_fast})")
    windows = load_calibration_windows(tok, args.dataset, args.nsamples, args.seqlen)
    print(f"Sampled {windows.shape} windows from {args.dataset}")
    print(f"Decoded sample[0][:50] = {tok.decode(windows[0, :50].tolist())!r}")
