"""Timing and reporting helpers for acoustic generation."""

import numpy as np
import torch


def synchronize_device(device):
    """Wait for accelerator work so wall-clock latency includes execution."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def report_cgl(latencies_ms):
    """Report per-window latency; batched windows are counted once."""
    if not latencies_ms:
        return
    values = np.asarray(latencies_ms, dtype=float)
    print(
        f"CGL (mel generation, {len(values)} chunk windows): "
        f"mean {values.mean():.2f} ms ± {values.std():.2f} ms; "
        f"p95 {np.percentile(values, 95):.2f} ms"
    )
