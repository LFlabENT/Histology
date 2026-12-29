"""Restrict training to the single device selected by the caller."""

import os
import torch


def lock_gpu(fraction):
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not selected or "," in selected or selected == "-1":
        raise RuntimeError(
            "Set CUDA_VISIBLE_DEVICES to one available GPU before training."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device.")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda:0")
