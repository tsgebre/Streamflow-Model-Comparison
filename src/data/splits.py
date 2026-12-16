# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Split index resolution and window enumeration (docs/design.md §c, §i).

A window is admissible for a split iff every one of its SEQ_LEN target days lies
inside that split. Windows are never truncated and never straddle a boundary.

The AR channel at window position 0 reads q at (window_start - 1), which for the
first window of a split is the last day of the preceding split. That is a past
observation of discharge, which is exactly what the AR channel represents at
inference time, and it is not target leakage: the targets remain wholly inside the
split. Arrays are loaded from 1980-01-01 (config.LOAD_START) precisely so this
predecessor day always exists.
"""

from __future__ import annotations

import numpy as np

from .config import SEQ_LEN, SPLIT_ORDER, SPLITS, STRIDE


def split_bounds(dates: np.ndarray) -> dict[str, tuple[int, int]]:
    """Inclusive integer index bounds (first, last) of each split in `dates`."""
    out: dict[str, tuple[int, int]] = {}
    for name in SPLIT_ORDER:
        s, e = SPLITS[name]
        s64, e64 = np.datetime64(s), np.datetime64(e)
        idx = np.where((dates >= s64) & (dates <= e64))[0]
        if idx.size == 0:
            raise ValueError(f"split {name} ({s}..{e}) not present in the loaded dates")
        if idx.size != idx[-1] - idx[0] + 1:
            raise ValueError(f"split {name} is not contiguous in the loaded dates")
        out[name] = (int(idx[0]), int(idx[-1]))
    return out


def window_starts(dates: np.ndarray, split: str,
                  seq_len: int = SEQ_LEN, stride: int = STRIDE) -> np.ndarray:
    """Start indices of every admissible window for `split`.

    A start `s` is admissible iff [s, s+seq_len-1] lies inside the split AND the AR
    predecessor index s-1 exists (s >= 1).
    """
    lo, hi = split_bounds(dates)[split]
    first = max(lo, 1)
    last = hi - seq_len + 1
    if last < first:
        return np.empty(0, dtype=np.int32)
    return np.arange(first, last + 1, stride, dtype=np.int32)


def build_window_index(dates: np.ndarray, n_basins: int,
                       seq_len: int = SEQ_LEN, stride: int = STRIDE
                       ) -> dict[str, np.ndarray]:
    """(n_windows, 2) int32 tables of (basin_index, start_index) per split.

    Ordered basin-major then start-ascending, so the table is deterministic.
    """
    tables: dict[str, np.ndarray] = {}
    for split in SPLIT_ORDER:
        starts = window_starts(dates, split, seq_len, stride)
        if starts.size == 0:
            tables[split] = np.empty((0, 2), dtype=np.int32)
            continue
        basin_col = np.repeat(np.arange(n_basins, dtype=np.int32), starts.size)
        start_col = np.tile(starts, n_basins)
        tables[split] = np.stack([basin_col, start_col], axis=1).astype(np.int32)
    return tables
