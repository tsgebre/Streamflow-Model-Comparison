# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Pipeline assembly and window extraction (docs/design.md §b, §c, §e, §i).

`build()` loads the 30 basins, computes PET, resolves splits, fits train-only
normalization, enumerates windows and writes the cache.

`extract_windows()` materializes a batch of windows on demand. Windows are stored as
(basin, start) index pairs rather than materialized tensors: the full train table is
156 270 windows, which as dense float32 arrays would be ~1.5 GiB, versus ~13 MB for
the contiguous per-basin series it slices from.

THE AR CHANNEL. For a window starting at day `s`, target position `i` corresponds to
absolute day `s + i` and its AR value is `q[s + i - 1]` — the *previous* day. This is
the single most leakage-prone line in the pipeline, so it is written once, here, and
verified by `tests/test_pipeline.py::test_ar_channel_is_lagged` against a synthetic
strictly-increasing ramp.
"""

from __future__ import annotations

import time

import numpy as np

from . import cache
from .config import (
    CACHE_DIR, DYNAMIC_FEATURES, SEQ_LEN, SPLIT_ORDER, STATIC_FEATURES, WARMUP_LEN,
)
from .loading import load_basin, load_statics, selected_basins
from .masking import effective_mask
from .normalize import Normalizer, fit
from .splits import build_window_index, split_bounds

# The AR channel reads q_{t-AR_LAG}. This MUST be 1: AR_LAG = 0 would feed the model
# q_t, i.e. the target itself. Named so that tests can set it to 0 and prove the
# leakage probe in tests/test_pipeline.py actually fails when the lag is wrong.
AR_LAG = 1


def build(cache_dir=CACHE_DIR, verbose: bool = True) -> dict:
    """Load, preprocess, normalize, window and cache. Returns the bundle."""
    t0 = time.perf_counter()
    basins = selected_basins()
    if verbose:
        print(f"loading {len(basins)} basins", flush=True)

    loaded = []
    for i, b in enumerate(basins, 1):
        loaded.append(load_basin(b["gauge_id"], b["huc"]))
        if verbose and (i % 10 == 0 or i == len(basins)):
            print(f"  {i}/{len(basins)}", flush=True)

    dates = loaded[0]["dates"]
    for rec in loaded[1:]:
        if not np.array_equal(rec["dates"], dates):
            raise ValueError(f"{rec['gauge_id']}: date axis differs from basin 0")

    dynamic = np.stack([r["dynamic"] for r in loaded])          # (B, T, F)
    q = np.stack([r["q"] for r in loaded])                       # (B, T)
    q_gap = np.stack([r["q_gap"] for r in loaded])               # (B, T)
    static, static_names = load_statics(basins)                  # (B, S)

    bounds = split_bounds(dates)
    norm = fit(dynamic, q, static, *bounds["train"],
               dynamic_names=DYNAMIC_FEATURES, static_names=static_names)
    windows = build_window_index(dates, len(basins))

    bundle = {
        "dates": dates,
        "dynamic": dynamic,
        "q": q,
        "q_gap": q_gap,
        "static": static,
        "windows": windows,
        "norm": norm.as_dict(),
        "gauge_ids": [b["gauge_id"] for b in basins],
        "hucs": [b["huc"] for b in basins],
        "dynamic_features": DYNAMIC_FEATURES,
        "static_features": static_names,
        "split_bounds": bounds,
        "seq_len": SEQ_LEN,
        "warmup_len": WARMUP_LEN,
    }
    cache.write(bundle, cache_dir)
    bundle["build_seconds"] = time.perf_counter() - t0
    if verbose:
        print(f"cache written in {bundle['build_seconds']:.1f} s", flush=True)
    return bundle


def load(cache_dir=CACHE_DIR) -> dict:
    """Read the cache, rebuilding it if absent."""
    if not cache.exists(cache_dir):
        return build(cache_dir)
    return cache.read(cache_dir)


def extract_windows(bundle: dict, split: str, rows: np.ndarray | None = None,
                    deliberate_mask: np.ndarray | None = None,
                    normalize: bool = True) -> dict:
    """Materialize windows for `split`.

    rows: indices into the split's window table; None means all of them.
    deliberate_mask: (n_windows, seq_len) bool, True where the AR value is withheld.
                     None means nothing is deliberately withheld (p = 0).

    Returns:
      x         (N, L, F)  dynamic forcings
      s         (N, S)     statics
      q_ar      (N, L)     AR channel, q_{t-1}; fill value where masked
      mask_flag (N, L)     effective flag: deliberately withheld OR truly unobserved
      mask_deliberate (N, L)
      gap_ar    (N, L)     real observation gaps in the AR channel only
      y         (N, L)     target q_t
      y_valid   (N, L)     True where the target is observed AND past warm-up
      prcp_raw  (N, L)     precipitation in mm/day, UNnormalized
      tmean_raw (N, L)     mean temperature in degC, UNnormalized
      pet_raw   (N, L)     Priestley-Taylor PET in mm/day, UNnormalized
      (the raw channels exist because the lstm_c physics penalties and the hybrid_b
       bucket cascade are defined on physical units -- mass in mm, a T<0 recession
       condition, a PET energy budget -- and must not be applied to standardized
       values)
      basin_idx (N,)
      start_idx (N,)
    """
    table = bundle["windows"][split]
    if rows is not None:
        table = table[np.asarray(rows, dtype=np.int64)]
    n, L = len(table), bundle["seq_len"]

    if deliberate_mask is None:
        deliberate = np.zeros((n, L), dtype=bool)
    else:
        deliberate = np.asarray(deliberate_mask, dtype=bool)
        if deliberate.shape != (n, L):
            raise ValueError(
                f"deliberate_mask must be {(n, L)}, got {deliberate.shape}")

    b_idx, s_idx = table[:, 0].astype(np.int64), table[:, 1].astype(np.int64)
    offsets = np.arange(L, dtype=np.int64)
    t_abs = s_idx[:, None] + offsets[None, :]        # target day indices
    ar_abs = t_abs - AR_LAG                           # AR reads the PREVIOUS day
    if ar_abs.size and ar_abs.min() < 0:
        raise AssertionError("AR index went negative; window enumeration is wrong")

    x = bundle["dynamic"][b_idx[:, None], t_abs]      # (N, L, F)
    fi = bundle["dynamic_features"]
    prcp_raw = x[..., fi.index("prcp")].astype(np.float32).copy()
    tmean_raw = x[..., fi.index("tmean")].astype(np.float32).copy()
    pet_raw = x[..., fi.index("pet")].astype(np.float32).copy()
    y = bundle["q"][b_idx[:, None], t_abs]            # (N, L)
    q_ar_raw = bundle["q"][b_idx[:, None], ar_abs]    # (N, L)
    gap_ar = bundle["q_gap"][b_idx[:, None], ar_abs]  # (N, L)
    s = bundle["static"][b_idx]

    norm = Normalizer.from_dict(bundle["norm"])
    if normalize:
        x = norm.transform_dynamic(x).astype(np.float32)
        s = norm.transform_static(s).astype(np.float32)
        q_ar = norm.transform_q(np.nan_to_num(q_ar_raw, nan=0.0)).astype(np.float32)
        fill = np.float32(0.0)  # 0 in NORMALIZED space == the train-split mean
    else:
        q_ar = np.nan_to_num(q_ar_raw, nan=0.0).astype(np.float32)
        fill = np.float32(norm.q_mean)

    flag = effective_mask(deliberate, gap_ar)
    q_ar = np.where(flag, fill, q_ar).astype(np.float32)

    y_valid = np.isfinite(y)
    y_valid[:, :bundle["warmup_len"]] = False         # warm-up excluded from the loss

    return {
        "x": x, "s": s, "q_ar": q_ar,
        "mask_flag": flag, "mask_deliberate": deliberate, "gap_ar": gap_ar,
        "y": np.nan_to_num(y, nan=0.0).astype(np.float32), "y_valid": y_valid,
        "prcp_raw": prcp_raw, "tmean_raw": tmean_raw, "pet_raw": pet_raw,
        "basin_idx": b_idx.astype(np.int32), "start_idx": s_idx.astype(np.int32),
    }


def split_day_counts(bundle: dict) -> dict[str, int]:
    return {k: int(hi - lo + 1) for k, (lo, hi) in bundle["split_bounds"].items()}


def window_counts(bundle: dict) -> dict[str, int]:
    return {k: int(len(bundle["windows"][k])) for k in SPLIT_ORDER}
