"""Fixed-length training windows for Neural ODE training ("multiple
shooting" style) -- far more stable than integrating a whole multi-day
trajectory in one shot with a randomly-initialized network."""

import numpy as np


def make_windows(r, v, split_idx, window_steps: int, stride: int = 1):
    states = np.concatenate([r, v], axis=1)
    valid = np.where(split_idx)[0]
    if len(valid) == 0:
        raise ValueError("split_idx has no True entries -- empty split.")
    lo, hi = valid.min(), valid.max()

    starts = [i for i in range(lo, hi - window_steps, stride)
              if split_idx[i] and split_idx[i + window_steps]]

    if not starts:
        raise ValueError(f"No valid windows of length {window_steps} fit in this split.")
    return np.array(starts), states


def gather_window_batch(states, starts, window_steps):
    offsets = np.arange(window_steps + 1)
    idx = starts[:, None] + offsets[None, :]
    return states[idx]