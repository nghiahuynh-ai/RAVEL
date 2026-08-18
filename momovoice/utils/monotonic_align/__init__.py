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


def maximum_path(value, mask):
    """Find the maximum monotonic path, using Cython when available.

    value: [b, t_x, t_y]
    mask: [b, t_x, t_y]
    """
    if maximum_path_c is None:
        return _maximum_path_torch(value, mask)

    value = value * mask
    device = value.device
    dtype = value.dtype
    value = value.data.cpu().numpy().astype(np.float32)
    path = np.zeros_like(value).astype(np.int32)
    mask = mask.data.cpu().numpy()

    t_x_max = mask.sum(1)[:, 0].astype(np.int32)
    t_y_max = mask.sum(2)[:, 0].astype(np.int32)
    maximum_path_c(path, value, t_x_max, t_y_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)
