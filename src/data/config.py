# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Pipeline configuration — single source of truth for paths, splits and features.

Mirrors `docs/design.md` §(b), §(c), §(e), §(i). Changing a constant here without
amending the design document is a drift; the design document is authoritative.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "camels_us" / "basin_dataset_public_v1p2"
FORCING_ROOT = DATA_ROOT / "basin_mean_forcing" / "daymet"
STREAMFLOW_ROOT = DATA_ROOT / "usgs_streamflow"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = PROJECT_ROOT / "cache"

BASINS_JSON = RESULTS_DIR / "basins_selected.json"
INVENTORY_CSV = RESULTS_DIR / "basin_inventory.csv"

# --- unit conversion (verified in T-001; see docs/design.md §b) ---------------
CFS_TO_MM_DAY = 0.028316846592 * 86400.0 * 1000.0  # divide by area_m2
MISSING_Q_SENTINEL = -998.0  # any q_cfs <= this is the -999.0 missing code

# --- splits (docs/design.md §c) ----------------------------------------------
# The loaded arrays start earlier than the train split so that the AR channel
# q_{t-1} is always defined for the first day of every split.
LOAD_START = np.datetime64("1980-01-01")
STUDY_END = np.datetime64("2010-09-30")

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("1980-10-01", "1995-09-30"),
    "val": ("1995-10-01", "2000-09-30"),
    "test": ("2000-10-01", "2010-09-30"),
}
SPLIT_ORDER = ("train", "val", "test")

# --- windowing (docs/design.md §i) -------------------------------------------
SEQ_LEN = 270
WARMUP_LEN = 90  # first WARMUP_LEN steps of each window are excluded from the loss
STRIDE = 1

# --- features (docs/design.md §b) --------------------------------------------
# `swe` is DROPPED (T-005): the Daymet lumped basin-mean forcing ships an all-zero SWE
# column -- verified as 0 nonzero values in 383,520 raw rows across all 30 basins. It is
# information-free, and normalizing it would divide by ~0. hybrid_b's internal S_snow
# state supersedes an observed SWE channel anyway.
DYNAMIC_FEATURES = [
    "prcp", "tmax", "tmin", "tmean", "srad", "vp", "dayl", "pet",
]

STATIC_FEATURES = [
    "elev_m", "slope_m_km", "frac_forest", "lat", "lon", "area_km2",
    "aridity_pet_over_p", "snow_fraction", "mean_p_mm_day", "mean_temp_c",
]

# Never admissible as model inputs. See docs/design.md §b for the reason on each.
FORBIDDEN_FEATURES = {
    "frac_q_zero": "computed over 1980-2010, spans the test period (target leakage)",
    "runoff_ratio": "function of observed discharge (mean_q/mean_p); target-derived",
    "mean_q_mm_day": "a discharge statistic; target-derived",
}

# Any train-split feature whose SD falls below this is a hard error, not something to
# floor with an epsilon. A silent epsilon floor hides a dead feature AND is a live
# hazard: if a nonzero value later entered a near-constant column, normalization would
# emit values of order 1/SD and destroy training without warning.
MIN_FEATURE_SD = 1e-6

# --- masking (docs/design.md §e) ---------------------------------------------
MASK_LEVELS = tuple(round(0.1 * i, 1) for i in range(11))  # 0.0 .. 1.0
BLOCK_MEAN_LEN = 30
N_TRAIN_SEEDS = 3
N_MASK_SEEDS = 3
# Disjoint ranges so a mask pattern can never coincide with a training augmentation
# pattern (docs/design.md §e).
TRAIN_SEEDS = (0, 1, 2)
MASK_SEEDS = (1000, 1001, 1002)

FORCING_COLUMNS = ["Year", "Mnth", "Day", "Hr",
                   "dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"]
STREAMFLOW_COLUMNS = ["gauge_id", "Year", "Mnth", "Day", "q_cfs", "qc_flag"]
