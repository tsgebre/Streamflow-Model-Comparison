# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""`persistence` — the autoregressive floor (docs/design.md §d, §e).

Q̂_t = q_{t-1}. Under masking the previous day may be withheld, so the rule fixed in
advance by amendment A3 applies:

  carry forward the most recent **unmasked** observation within the window; if none
  exists at or before the current position, fall back to the **train-period mean
  discharge for that basin**.

At *p* = 1.0 nothing is ever observed, so every prediction is that per-basin constant.
That is the correct and honest behaviour — a persistence forecaster with no observations
has nothing but a climatological level — and it is why `persistence` anchors the low end
of the robustness axis. It also makes `persistence` at *p* = 1.0 a weaker relative of
`climatology`, which has a day-of-year cycle rather than one number.

No parameters, no training. Deterministic given the mask.
"""

from __future__ import annotations

import numpy as np


def train_basin_means(bundle: dict) -> np.ndarray:
    """(n_basins,) mean train-split discharge in mm/day; NaN days excluded."""
    lo, hi = bundle["split_bounds"]["train"]
    q = bundle["q"][:, lo:hi + 1]
    out = np.empty(q.shape[0], dtype=np.float32)
    for b in range(q.shape[0]):
        vals = q[b][np.isfinite(q[b])]
        if vals.size == 0:
            raise ValueError(f"basin index {b} has no train observations")
        out[b] = vals.mean()
    return out


def predict(q_ar_raw: np.ndarray, mask_flag: np.ndarray,
            basin_means: np.ndarray, basin_idx: np.ndarray) -> np.ndarray:
    """(N, L) predictions in mm/day.

    q_ar_raw   (N, L) AR channel in RAW mm/day (the fill value at masked positions is
                      ignored — `mask_flag` decides what is observed).
    mask_flag  (N, L) True where the AR value is unavailable (deliberate OR real gap).
    """
    q = np.asarray(q_ar_raw, dtype=np.float32)
    m = np.asarray(mask_flag, dtype=bool)
    if q.shape != m.shape:
        raise ValueError(f"shape mismatch: q_ar {q.shape} vs mask_flag {m.shape}")

    n, L = q.shape
    fallback = np.asarray(basin_means, dtype=np.float32)[
        np.asarray(basin_idx, dtype=np.int64)]

    # Carry forward the most recent observed value; vectorized over the batch.
    # `last` holds the running carry, seeded with the per-basin fallback so positions
    # before the first observation take the constant.
    out = np.empty((n, L), dtype=np.float32)
    last = fallback.copy()
    seen = np.zeros(n, dtype=bool)
    for t in range(L):
        observed = ~m[:, t]
        last = np.where(observed, q[:, t], last)
        seen |= observed
        out[:, t] = np.where(seen, last, fallback)
    return out
