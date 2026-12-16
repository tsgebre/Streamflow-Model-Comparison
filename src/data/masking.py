# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""AR-channel masking generators (docs/design.md §e).

Two patterns, both returning a boolean array of shape (..., seq_len) that is True
where the AR value is deliberately withheld:

  iid    each position independently withheld with probability p
  block  contiguous outages of mean length BLOCK_MEAN_LEN (30 days)

Deliberate masks are kept in a separate array from real observation gaps; the
effective mask flag handed to a model is their logical OR, but the two are never
merged in storage, so a degradation curve can never be contaminated by data gaps
(see `effective_mask`).

Determinism: every generator takes an explicit seed and uses only
`np.random.default_rng`, so the same (seed, p, shape) always yields the same mask.
p = 0.0 and p = 1.0 are exactly deterministic and consume no randomness.
"""

from __future__ import annotations

import numpy as np

from .config import BLOCK_MEAN_LEN, SEQ_LEN


def iid_mask(n_windows: int, seq_len: int, p: float, seed: int) -> np.ndarray:
    """Bernoulli(p) mask, shape (n_windows, seq_len)."""
    _check_p(p)
    if p == 0.0:
        return np.zeros((n_windows, seq_len), dtype=bool)
    if p == 1.0:
        return np.ones((n_windows, seq_len), dtype=bool)
    rng = np.random.default_rng(seed)
    return rng.random((n_windows, seq_len)) < p


def block_mask(n_windows: int, seq_len: int, p: float, seed: int,
               mean_len: int = BLOCK_MEAN_LEN) -> np.ndarray:
    """Contiguous-outage mask, shape (n_windows, seq_len).

    The number of withheld positions per window is exactly `round(p * seq_len)`. It is
    split into `n_blocks = max(1, round(target / mean_len))` blocks of as-equal-as-possible
    length, so the realized mean block length stays close to `mean_len` at every p. Block
    positions come from a uniformly random composition of the free positions into
    n_blocks+1 gaps (stars and bars).

    PER-POSITION COVERAGE IS NOT UNIFORM, and this is inherent rather than a bug. The
    *composition* is uniform over admissible placements, but a contiguous block of length
    B inside a bounded window can cover an interior position from B different offsets and
    an edge position from far fewer, so the first and last ~B positions are systematically
    under-masked. Measured at p = 0.5, seq_len = 270: position 0 -> 0.030, position 30 ->
    0.643, position 135 -> 0.528, position 269 -> 0.027.

    Consequences, all checked: the per-window masked count is exact and unaffected; over
    the post-warm-up region [90:270] the realized rate is within 0.7 pp of nominal at
    every p; and because windows are enumerated at stride 1, the per-calendar-day rate
    aggregates to the target almost exactly (p = 0.5 -> 0.49966). The edge deficit would
    only distort a per-position / lead-time analysis, where the last ~30 positions of
    each window are markedly under-masked. Do not read a per-position degradation curve
    off block masks without correcting for this.

    Adjacent blocks may abut when a gap is zero, merging into one longer run. That is
    realistic and is not corrected for.
    """
    _check_p(p)
    if p == 0.0:
        return np.zeros((n_windows, seq_len), dtype=bool)
    if p == 1.0:
        return np.ones((n_windows, seq_len), dtype=bool)

    target = int(round(p * seq_len))
    if target <= 0:
        return np.zeros((n_windows, seq_len), dtype=bool)
    if target >= seq_len:
        return np.ones((n_windows, seq_len), dtype=bool)

    n_blocks = max(1, int(round(target / mean_len)))
    n_blocks = min(n_blocks, target)  # cannot have more blocks than masked days

    base, extra = divmod(target, n_blocks)
    lengths = np.full(n_blocks, base, dtype=np.int64)
    lengths[:extra] += 1

    free = seq_len - target
    rng = np.random.default_rng(seed)
    out = np.zeros((n_windows, seq_len), dtype=bool)

    for w in range(n_windows):
        gaps = _random_composition(free, n_blocks + 1, rng)
        pos = 0
        for b in range(n_blocks):
            pos += gaps[b]
            out[w, pos:pos + lengths[b]] = True
            pos += lengths[b]
    return out


def _random_composition(total: int, parts: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random composition of `total` into `parts` non-negative integers."""
    if parts <= 1:
        return np.array([total], dtype=np.int64)
    if total == 0:
        return np.zeros(parts, dtype=np.int64)
    cuts = np.sort(rng.choice(total + parts - 1, size=parts - 1, replace=False))
    out = np.empty(parts, dtype=np.int64)
    prev = -1
    for i, c in enumerate(cuts):
        out[i] = c - prev - 1
        prev = c
    out[-1] = total + parts - 1 - 1 - prev
    return out


def make_mask(pattern: str, n_windows: int, p: float, seed: int,
              seq_len: int = SEQ_LEN) -> np.ndarray:
    if pattern == "iid":
        return iid_mask(n_windows, seq_len, p, seed)
    if pattern == "block":
        return block_mask(n_windows, seq_len, p, seed)
    raise ValueError(f"unknown masking pattern {pattern!r}")


def effective_mask(deliberate: np.ndarray, real_gap: np.ndarray) -> np.ndarray:
    """The flag a model sees: deliberately withheld OR genuinely unobserved.

    Inputs are kept separate in storage so that degradation attributable to the
    experimental treatment is never confused with degradation from data gaps.
    """
    if deliberate.shape != real_gap.shape:
        raise ValueError(
            f"shape mismatch: deliberate {deliberate.shape} vs real_gap {real_gap.shape}")
    return deliberate | real_gap


def run_lengths(mask_row: np.ndarray) -> np.ndarray:
    """Lengths of the contiguous True runs in a 1-D boolean mask."""
    m = np.asarray(mask_row, dtype=bool)
    if not m.any():
        return np.empty(0, dtype=np.int64)
    padded = np.concatenate(([False], m, [False]))
    d = np.diff(padded.astype(np.int8))
    return (np.where(d == -1)[0] - np.where(d == 1)[0]).astype(np.int64)


def _check_p(p: float) -> None:
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"masking fraction p must lie in [0, 1], got {p}")
