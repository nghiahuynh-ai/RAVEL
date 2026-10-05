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


def report_ttfc(ttfc_ms, ttfc_waveform_ms=()):
    """Report time-to-first-chunk per synthesis call (one batch counts once).

    ``ttfc_ms`` runs from phonemisation to the first generated mel window;
    ``ttfc_waveform_ms`` adds vocoding that window, i.e. the first audible chunk.
    The median is the headline figure: the first call also pays CUDA warm-up.
    """
    for label, latencies in (("mel", ttfc_ms), ("incl. vocoder", ttfc_waveform_ms)):
        if not len(latencies):
            continue
        values = np.asarray(latencies, dtype=float)
        print(
            f"TTFC ({label}, {len(values)} calls): "
            f"median {np.median(values):.2f} ms; mean {values.mean():.2f} ms ± {values.std():.2f} ms; "
            f"p95 {np.percentile(values, 95):.2f} ms; first call {values[0]:.2f} ms"
        )
