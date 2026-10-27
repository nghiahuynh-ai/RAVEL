import numpy as np
import torch

try:
    from momovoice.utils.monotonic_align.core import maximum_path_c
except ImportError:
    maximum_path_c = None


def _maximum_path_torch(value, mask):
    """Pure-PyTorch MAS fallback for environments without the Cython extension."""
    path = torch.zeros_like(value)
    scores = value.float() * mask.float()
    max_neg_value = -1e9

    for batch_idx in range(value.shape[0]):
        t_x = int(mask[batch_idx].sum(dim=0)[0].item())
        t_y = int(mask[batch_idx].sum(dim=1)[0].item())
        if t_x == 0 or t_y == 0:
            continue

        score = scores[batch_idx, :t_x, :t_y]
        for y_idx in range(t_y):
            x_start = max(0, t_x + y_idx - t_y)
            x_end = min(t_x, y_idx + 1)
            for x_idx in range(x_start, x_end):
                if x_idx == 0:
                    best_previous = 0.0 if y_idx == 0 else max_neg_value
                elif x_idx == y_idx:
                    best_previous = score[x_idx - 1, y_idx - 1]
                else:
                    best_previous = torch.maximum(score[x_idx, y_idx - 1], score[x_idx - 1, y_idx - 1])
                score[x_idx, y_idx] = best_previous + score[x_idx, y_idx]

        x_idx = t_x - 1
        for y_idx in range(t_y - 1, -1, -1):
            path[batch_idx, x_idx, y_idx] = 1
            if x_idx != 0 and (x_idx == y_idx or score[x_idx, y_idx - 1] < score[x_idx - 1, y_idx - 1]):
                x_idx -= 1

    return path


# Host staging buffers reused across calls. Allocating fresh [B, T_x, T_y] host
# arrays every step means ~80k new page faults per step, and with
# kernel.numa_balancing=1 on a fragmented host each fault costs ~500 us of failed
# page migration/compaction, collapsing training to ~0.1 it/s. Pinned buffers
# are faulted once and never migrated.
_host_buffers = {}


def _host_buffer(name, shape, dtype, pin):
    numel = int(np.prod(shape))
    buf = _host_buffers.get(name)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(int(numel * 1.25), dtype=dtype, pin_memory=pin)
        _host_buffers[name] = buf
    return buf[:numel].view(shape)


def maximum_path(value, mask):
    """Find the maximum monotonic path, using Cython when available.

    value: [b, t_x, t_y]
    mask: [b, t_x, t_y]
    """
    if maximum_path_c is None:
        return _maximum_path_torch(value, mask)

    device = value.device
    dtype = value.dtype
    pin = device.type == "cuda"
    value = (value * mask).float()
    t_x_max = mask.sum(1)[:, 0].to(torch.int32).cpu().numpy()
    t_y_max = mask.sum(2)[:, 0].to(torch.int32).cpu().numpy()

    value_host = _host_buffer("value", value.shape, torch.float32, pin)
    value_host.copy_(value)
    path_host = _host_buffer("path", value.shape, torch.int32, pin)
    path_host.zero_()
    maximum_path_c(path_host.numpy(), value_host.numpy(), t_x_max, t_y_max)
    return torch.empty(path_host.shape, device=device, dtype=dtype).copy_(path_host)
