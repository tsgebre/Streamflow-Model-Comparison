# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Training-time AR masking augmentation (docs/design.md §e, amendment A6).

Per window: p ~ Uniform(0, 1) continuous — NOT the 11-point evaluation grid — and the
pattern drawn 50/50 iid or block. The pattern mix matters: augmenting on iid only would
make block-masked evaluation a distribution shift that handicaps `lstm_a2`, and
`lstm_a2` has to be the strongest honest control rather than a straw man.

Applies to `lstm_a2`, `lstm_c` and (in T-006) `hybrid_b`. `lstm_a` and `lstm_f` are
trained without it.

Seeds come from the TRAIN_SEEDS range (0, 1, 2), disjoint from the mask-realization
seeds (1000, 1001, 1002), so a training augmentation pattern can never coincide with an
evaluation mask.
"""

from __future__ import annotations

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.masking import block_mask, iid_mask  # noqa: E402


def sample_augmentation(n_windows: int, seq_len: int,
                        rng: np.random.Generator) -> np.ndarray:
    """(n_windows, seq_len) bool mask. Each window gets its own p and pattern."""
    out = np.zeros((n_windows, seq_len), dtype=bool)
    ps = rng.uniform(0.0, 1.0, size=n_windows)
    use_block = rng.random(n_windows) < 0.5
    for i in range(n_windows):
        seed = int(rng.integers(0, 2**31 - 1))
        fn = block_mask if use_block[i] else iid_mask
        out[i] = fn(1, seq_len, float(ps[i]), seed)[0]
    return out


def augmentation_stats(n: int, seq_len: int, seed: int) -> dict:
    """Diagnostics used by the tests and the profiling report."""
    rng = np.random.default_rng(seed)
    m = sample_augmentation(n, seq_len, rng)
    rates = m.mean(axis=1)
    return {
        "n_windows": n,
        "mean_rate": float(rates.mean()),
        "rate_min": float(rates.min()),
        "rate_max": float(rates.max()),
        "frac_fully_masked": float((rates == 1.0).mean()),
        "frac_unmasked": float((rates == 0.0).mean()),
    }
