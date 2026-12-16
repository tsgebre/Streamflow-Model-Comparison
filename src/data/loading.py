# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Basin loading — forcings, streamflow, static attributes, PET.

Reuses the conventions verified in T-001 (`src/data_audit.py`, TESTER-confirmed on
all 677 basins): basin area from line 3 of the forcing header, `-999.0` discharge
mapped to NaN and never to zero, Priestley-Taylor PET from Daymet columns.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import (
    BASINS_JSON, CFS_TO_MM_DAY, DYNAMIC_FEATURES, FORCING_COLUMNS, FORCING_ROOT,
    INVENTORY_CSV, LOAD_START, MISSING_Q_SENTINEL, STATIC_FEATURES, STREAMFLOW_COLUMNS,
    STREAMFLOW_ROOT, STUDY_END,
)
from .pet import priestley_taylor_pet


def selected_basins() -> list[dict]:
    """The 30 study basins, in gauge_id order, from the T-003 selection artifact."""
    payload = json.loads(BASINS_JSON.read_text())
    return sorted(payload["basins"], key=lambda b: b["gauge_id"])


def read_forcing(gauge_id: str, huc: str) -> tuple[float, float, float, pd.DataFrame]:
    """Return (lat, elev_m, area_m2, daily frame indexed by date)."""
    path = FORCING_ROOT / huc / f"{gauge_id}_lump_cida_forcing_leap.txt"
    with open(path) as fh:
        lat = float(fh.readline().strip())
        elev_m = float(fh.readline().strip())
        area_m2 = float(fh.readline().strip())

    df = pd.read_csv(path, sep=r"\s+", skiprows=4, header=None, names=FORCING_COLUMNS)
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
    df = df.drop(columns=["Year", "Mnth", "Day", "Hr"]).set_index("date").sort_index()
    return lat, elev_m, area_m2, df


def read_streamflow(gauge_id: str, huc: str, area_m2: float) -> pd.DataFrame:
    """Discharge in mm/day indexed by date. `-999.0` becomes NaN, never zero."""
    path = STREAMFLOW_ROOT / huc / f"{gauge_id}_streamflow_qc.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None, names=STREAMFLOW_COLUMNS,
                     dtype={"gauge_id": str, "qc_flag": str})
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
    df = df.drop(columns=["gauge_id", "Year", "Mnth", "Day"]).set_index("date").sort_index()

    df["q_cfs"] = df["q_cfs"].astype(float)
    df.loc[df["q_cfs"] <= MISSING_Q_SENTINEL, "q_cfs"] = np.nan
    df["q_mm_day"] = df["q_cfs"] * CFS_TO_MM_DAY / area_m2
    return df


def load_basin(gauge_id: str, huc: str) -> dict:
    """Assemble one basin's aligned dynamic array, target and real-gap flag.

    Arrays span LOAD_START..STUDY_END on a gap-free daily calendar, so the AR
    channel q_{t-1} is defined for every day of every split.

    Returns keys:
      dates      (T,)   datetime64[D]
      dynamic    (T, F) float32, columns == DYNAMIC_FEATURES
      q          (T,)   float32, NaN where the observation is missing
      q_gap      (T,)   bool, True where the observation is genuinely missing
      lat/elev_m/area_m2
    """
    lat, elev_m, area_m2, fdf = read_forcing(gauge_id, huc)
    qdf = read_streamflow(gauge_id, huc, area_m2)

    dates = pd.date_range(LOAD_START, STUDY_END, freq="D")
    fdf = fdf.reindex(dates)
    if fdf[["prcp", "tmax", "tmin", "srad", "vp", "dayl", "swe"]].isna().any().any():
        raise ValueError(f"{gauge_id}: forcing has gaps in {LOAD_START}..{STUDY_END}")

    fdf["tmean"] = 0.5 * (fdf["tmax"] + fdf["tmin"])
    fdf["pet"] = priestley_taylor_pet(
        dates, fdf["srad"].to_numpy(), fdf["dayl"].to_numpy(),
        fdf["tmax"].to_numpy(), fdf["tmin"].to_numpy(), fdf["vp"].to_numpy(),
        lat, elev_m,
    )

    q = qdf["q_mm_day"].reindex(dates).to_numpy(dtype=np.float64)
    return {
        "gauge_id": gauge_id,
        "huc": huc,
        "dates": dates.to_numpy().astype("datetime64[D]"),
        "dynamic": fdf[DYNAMIC_FEATURES].to_numpy(dtype=np.float32),
        "q": q.astype(np.float32),
        "q_gap": ~np.isfinite(q),
        "lat": lat,
        "elev_m": elev_m,
        "area_m2": area_m2,
    }


def assert_no_forbidden(names) -> None:
    """Raise if any target-derived feature has reached the model input path.

    Called at load time on the resolved static-feature list. See docs/design.md §b:
    `frac_q_zero` spans the test period, `runoff_ratio` and `mean_q_mm_day` are
    functions of observed discharge.
    """
    from .config import FORBIDDEN_FEATURES

    offenders = sorted(set(names) & set(FORBIDDEN_FEATURES))
    if offenders:
        detail = "; ".join(f"{n} ({FORBIDDEN_FEATURES[n]})" for n in offenders)
        raise ValueError(
            f"forbidden feature(s) in the model input path: {detail}. "
            "See docs/design.md section (b)."
        )


def load_statics(basins: list[dict], feature_names=None) -> tuple[np.ndarray, list[str]]:
    """Static matrix (n_basins, n_static) in gauge_id order, forbidden-checked."""
    names = list(STATIC_FEATURES if feature_names is None else feature_names)
    assert_no_forbidden(names)

    inv = pd.read_csv(INVENTORY_CSV, dtype={"gauge_id": str, "huc": str})
    inv["area_km2"] = inv["area_m2_forcing"] / 1.0e6
    inv = inv.set_index("gauge_id")

    missing = [n for n in names if n not in inv.columns]
    if missing:
        raise ValueError(f"static features absent from the inventory: {missing}")

    rows = [inv.loc[b["gauge_id"], names].to_numpy(dtype=np.float64) for b in basins]
    arr = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(arr).all():
        bad = [basins[i]["gauge_id"] for i in np.where(~np.isfinite(arr).all(axis=1))[0]]
        raise ValueError(f"non-finite static attributes for {bad}")
    return arr, names
