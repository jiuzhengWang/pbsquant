"""Structured JSON result recording for PBS quantization experiments.

Every run of ``main.py --results_json PATH`` writes one JSON file containing the
full argument set, provenance (git commit / dirty state / submodules), software
and hardware environment, and all measured metrics. Writes are atomic
(tmp file + rename) and incremental: the file is rewritten after PPL and again
after lm-eval, with ``status`` tracking progress.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except Exception as exc:  # pragma: no cover - provenance is best effort
        return f"<error: {exc}>"


def git_info() -> dict:
    porcelain = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "describe": _run(["git", "describe", "--tags", "--always", "--dirty"]),
        "dirty": bool(porcelain),
        "dirty_files": porcelain.splitlines() if porcelain else [],
        "submodules": _run(["git", "submodule", "status"]).splitlines(),
    }


def env_info() -> dict:
    info = {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "hf_datasets_offline": os.environ.get("HF_DATASETS_OFFLINE"),
    }
    for mod in ("torch", "transformers", "datasets", "lm_eval", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    info["driver"] = _run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"]
    ).splitlines()[:1]
    return info


def model_fingerprint(model_path: str) -> dict:
    """Hash config + weight index so results can be tied to exact weights."""
    out = {"path": str(model_path)}
    p = Path(model_path)
    h = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        f = p / name
        if f.exists():
            h.update(f.read_bytes())
    shards = sorted(p.glob("*.safetensors"))
    for s in shards:
        h.update(f"{s.name}:{s.stat().st_size}".encode())
    out["sha256_config_index_shards"] = h.hexdigest()
    out["num_shards"] = len(shards)
    return out


class ResultsRecorder:
    def __init__(self, path: str | None, args):
        self.path = Path(path) if path else None
        self.t0 = time.time()
        self.data = {
            "schema": "pbs-eval/v1",
            "status": "started",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "args": {k: v for k, v in sorted(vars(args).items())},
            "git": git_info(),
            "env": env_info(),
            "model_fingerprint": model_fingerprint(args.model),
            "ppl": {},
            "lm_eval": None,
        }
        self.flush()

    def flush(self):
        if self.path is None:
            return
        self.data["elapsed_sec"] = round(time.time() - self.t0, 1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, default=str))
        os.replace(tmp, self.path)

    def set(self, key, value, status=None):
        self.data[key] = value
        if status:
            self.data["status"] = status
        self.flush()

    def add_ppl(self, dataset: str, ppl: float):
        self.data["ppl"][dataset] = ppl
        self.data["status"] = f"ppl_{dataset}_done"
        self.flush()

    def finish(self):
        self.data["status"] = "ok"
        self.data["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.flush()
