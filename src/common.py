"""Shared paths, seeding, memory-cap and model/param utilities.

This module is the single source of truth for where assets live and how we
emulate a T4-class 16 GB GPU on the A800 we actually run on.  The systems
question is about a 16 GB card, so every training run installs a hard
per-process memory cap (via torch.cuda.set_per_process_memory_fraction).  A
config that exceeds the cap raises a genuine CUDA OOM -- it exceeded our
16 GiB allocator cap; this is a capacity approximation, not a physical T4 run.
"""
import os
import random

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(PROJECT_ROOT, "assets")
MODEL_PATH = os.path.join(ASSETS, "Qwen2.5-0.5B")
OASST1_DIR = os.path.join(ASSETS, "oasst1")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")

for _d in (DATA_DIR, METRICS_DIR, PLOTS_DIR, RUNS_DIR):
    os.makedirs(_d, exist_ok=True)

TRAIN_JSONL = os.path.join(DATA_DIR, "train.jsonl")
VAL_JSONL = os.path.join(DATA_DIR, "val.jsonl")

# T4-class reference budget (a real T4 has 16 GiB total; ~15 GiB usable after
# the CUDA context).  We cap the caching allocator to this many GiB.
T4_MEM_CAP_GB = 16.0


def set_seed(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def cap_gpu_memory(cap_gb: float = T4_MEM_CAP_GB, device: int = 0):
    """Hard-cap the process to `cap_gb` GiB of GPU memory on `device`.

    Returns (fraction, total_gb).  Exceeding the cap later raises a real OOM,
    which is how we test T4 feasibility on a larger card.
    """
    import torch
    if not torch.cuda.is_available():
        return None, None
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    total_gb = total_bytes / (1024 ** 3)
    fraction = min(1.0, (cap_gb * (1024 ** 3)) / total_bytes)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return fraction, total_gb


def count_params(model):
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def bytes_human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:3.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total
