# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""`climatology` — the zero-skill floor (docs/design.md §d).

Day-of-year mean discharge per basin, computed on the **train split only** and smoothed
over a ±5-day centred window (11 days; amendment A8). With 15 train water years that is
165 observations behind each day-of-year value.

No parameters, no training, no AR channel. Deterministic.

Day-of-year handling: Feb 29 is folded onto DOY 59 (Feb 28) so that leap and non-leap
years share one 365-slot table, and the smoothing window wraps at the year boundary —
31 December and 1 January are 1 day apart, not 364.
"""

from __future__ import annotations

import numpy as np

SMOOTH_HALF_WIDTH = 5
N_DOY = 365


def day_of_year_index(dates: np.ndarray) -> np.ndarray:
    """0-based DOY in [0, 364], with Feb 29 folded onto Feb 28."""
    d = dates.astype("datetime64[D]")
    year_start = d.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (d - year_start).astype(int)  # 0-based, 0..365

    years = d.astype("datetime64[Y]").astype(int) + 1970
    leap = ((years % 4 == 0) & (years % 100 != 0)) | (years % 400 == 0)
    # In a leap year, DOY >= 59 (Mar 1 onward, 0-based) is shifted back by one so the
    # table stays 365 slots; Feb 29 (0-based 59) collapses onto Feb 28 (58).
    doy = np.where(leap & (doy >= 59), doy - 1, doy)
    return np.clip(doy, 0, N_DOY - 1)


def fit(bundle: dict, half_width: int = SMOOTH_HALF_WIDTH) -> np.ndarray:
    """Return (n_basins, 365) smoothed day-of-year mean discharge in mm/day.

    Uses train-split days only. Missing discharge is excluded, never zero-filled.
    """
    lo, hi = bundle["split_bounds"]["train"]
    dates = bundle["dates"][lo:hi + 1]
    q = bundle["q"][:, lo:hi + 1]
    doy = day_of_year_index(dates)

    n_b = q.shape[0]
    valid = np.isfinite(q)
    tot = np.zeros((n_b, N_DOY), dtype=np.float64)
    cnt = np.zeros((n_b, N_DOY), dtype=np.float64)
    for b in range(n_b):
        np.add.at(tot[b], doy[valid[b]], q[b][valid[b]])
        np.add.at(cnt[b], doy[valid[b]], 1.0)

    # Circular smoothing over +/- half_width days.
    width = 2 * half_width + 1
    idx = (np.arange(N_DOY)[:, None] + np.arange(-half_width, half_width + 1)[None, :]) % N_DOY
    tot_s = tot[:, idx].sum(axis=2)
    cnt_s = cnt[:, idx].sum(axis=2)
    if not (cnt_s > 0).all():
        raise ValueError("a day-of-year slot has no train observations after smoothing")
    assert idx.shape == (N_DOY, width)
    return (tot_s / cnt_s).astype(np.float32)


def predict(table: np.ndarray, bundle: dict, basin_idx: np.ndarray,
            start_idx: np.ndarray, seq_len: int) -> np.ndarray:
    """(N, seq_len) predictions in mm/day for the given windows."""
    offsets = np.arange(seq_len, dtype=np.int64)
    t_abs = np.asarray(start_idx, dtype=np.int64)[:, None] + offsets[None, :]
    doy = day_of_year_index(bundle["dates"][t_abs.ravel()]).reshape(t_abs.shape)
    return table[np.asarray(basin_idx, dtype=np.int64)[:, None], doy].astype(np.float32)
