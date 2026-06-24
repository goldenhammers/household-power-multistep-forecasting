from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def device_info() -> dict[str, Any]:
    return {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }


def now_time() -> float:
    return time.time()


def enforce_single_gpu0() -> dict[str, Any]:
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "0":
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be exactly '0', got {visible!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this stage")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError(f"Expected exactly one visible CUDA device, got {count}")
    return {
        "CUDA_VISIBLE_DEVICES": visible,
        "cuda_available": True,
        "cuda_device_count": count,
        "actual_device": "cuda:0",
        "gpu_name": torch.cuda.get_device_name(0),
        "single_gpu_only": True,
    }
