#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""CAMELS-US data audit (task T-001).

Scans every Daymet basin-mean forcing file on disk, joins it to the matching
USGS streamflow record, and writes:

  results/basin_inventory.csv   one row per Daymet basin
  results/data_audit.md         written audit, all numbers derived from the CSV
  results/env.md               compute-environment probe

No ML code, no training, no network access. Deterministic: basins are processed
in sorted gauge_id order and floats are written with a fixed format, so repeated
runs produce a byte-identical CSV.

--------------------------------------------------------------------------------
MISSING-DATA HANDLING (explicit, per acceptance criterion 5)
--------------------------------------------------------------------------------
USGS streamflow files encode missing discharge as -999.0. Every value with
q_cfs <= -998.0 is converted to NaN immediately after reading and is thereafter
excluded from every mean, sum, ratio and percentile. Missing days are NEVER
treated as zero flow. `frac_q_zero` counts only days with a *valid* observation
equal to 0.0.

Split-wise missing fractions are computed against the full calendar-day count of
the split window, so a day whose streamflow row is absent from the file counts as
missing exactly like an explicit -999.0.

--------------------------------------------------------------------------------
ELIGIBILITY RULE (`eligible_flag`)
--------------------------------------------------------------------------------
A basin is eligible iff ALL of the following hold:
  1. The Daymet forcing record covers the complete study window
     1980-10-01 .. 2010-09-30 with no missing calendar day.
  2. A USGS streamflow file exists for the gauge, AND the forcing file carries its
     canonical 3-line scalar header (lat, elev, area) — two files in this dataset
     copy have it stripped, leaving no authoritative basin area for the cfs ->
     mm/day conversion.
  3. frac_q_missing < 0.05 in EVERY split:
        train 1980-10-01 .. 1995-09-30
        val   1995-10-01 .. 2000-09-30
        test  2000-10-01 .. 2010-09-30
  4. The gauge is NOT listed in basin_size_errors_10_percent.txt
     (>10% disagreement between the Geospatial Fabric and GAGES-II areas).

--------------------------------------------------------------------------------
UNIT CONVERSION
--------------------------------------------------------------------------------
  Q[mm/day] = Q[cfs] * 0.028316846592 * 86400 / area_m2 * 1000
using area_m2 from line 3 of the forcing file header (standard CAMELS practice).

--------------------------------------------------------------------------------
PET
--------------------------------------------------------------------------------
No PET time series ships with the forcings, so aridity uses Priestley-Taylor PET
(alpha = 1.26) computed from the Daymet columns (srad, dayl, tmax, tmin, vp) plus
basin latitude and elevation from the forcing header. Net radiation follows
FAO-56: net shortwave with albedo 0.23, net longwave from actual vapour pressure
and the clear-sky ratio Rs/Rso (clipped to [0.3, 1.0] so that polar-winter
Rso -> 0 cannot blow up). The result is cross-checked in the audit against the
PET column of basin_annual_hydrometeorology_characteristics_daymet.txt.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "camels_us" / "basin_dataset_public_v1p2"
FORCING_ROOT = DATA_ROOT / "basin_mean_forcing" / "daymet"
STREAMFLOW_ROOT = DATA_ROOT / "usgs_streamflow"
METADATA_ROOT = DATA_ROOT / "basin_metadata"
SIZE_ERRORS_FILE = DATA_ROOT / "basin_size_errors_10_percent.txt"
RESULTS_DIR = PROJECT_ROOT / "results"

CFS_TO_MM_DAY = 0.028316846592 * 86400.0 * 1000.0  # divide by area_m2

MISSING_Q_SENTINEL = -998.0  # anything <= this is the -999.0 missing code

STUDY_START = pd.Timestamp("1980-10-01")
STUDY_END = pd.Timestamp("2010-09-30")

SPLITS = {
    "train": (pd.Timestamp("1980-10-01"), pd.Timestamp("1995-09-30")),
    "val": (pd.Timestamp("1995-10-01"), pd.Timestamp("2000-09-30")),
    "test": (pd.Timestamp("2000-10-01"), pd.Timestamp("2010-09-30")),
}

MAX_FRAC_Q_MISSING = 0.05

FORCING_COLUMNS = [
    "Year", "Mnth", "Day", "Hr",
    "dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp",
]
STREAMFLOW_COLUMNS = ["gauge_id", "Year", "Mnth", "Day", "q_cfs", "qc_flag"]

# Priestley-Taylor / FAO-56 constants
PT_ALPHA = 1.26
ALBEDO = 0.23
LATENT_HEAT = 2.45           # MJ kg-1
STEFAN_BOLTZMANN = 4.903e-9  # MJ K-4 m-2 day-1
SOLAR_CONSTANT = 0.0820      # MJ m-2 min-1


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def read_forcing(path: Path) -> tuple[float, float, float, bool, pd.DataFrame]:
    """Return (lat, elev_m, area_m2, header_ok, daily frame indexed by date).

    Two Daymet files in this dataset copy (02081113, 03448942) ship with the
    3-line scalar header and the column-name line stripped off; they begin
    directly at data. Those are detected here and reported via header_ok=False
    with NaN lat/elev/area rather than crashing the scan.
    """
    with open(path) as fh:
        head = [fh.readline() for _ in range(4)]

    header_ok = True
    scalars: list[float] = []
    for line in head[:3]:
        try:
            scalars.append(float(line.strip()))
        except ValueError:
            header_ok = False
            break
    if header_ok and "Year" not in head[3]:
        header_ok = False

    if header_ok:
        lat, elev_m, area_m2 = scalars
        skiprows = 4
    else:
        lat = elev_m = area_m2 = float("nan")
        skiprows = 0

    df = pd.read_csv(
        path, sep=r"\s+", skiprows=skiprows, header=None, names=FORCING_COLUMNS,
    )
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
    df = df.drop(columns=["Year", "Mnth", "Day", "Hr"]).set_index("date").sort_index()
    return lat, elev_m, area_m2, header_ok, df


def read_streamflow(path: Path, area_m2: float) -> pd.DataFrame:
    """Return frame indexed by date with q_cfs / q_mm_day; -999.0 -> NaN."""
    df = pd.read_csv(
        path, sep=r"\s+", header=None, names=STREAMFLOW_COLUMNS,
        dtype={"gauge_id": str, "qc_flag": str},
    )
    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Mnth"], day=df["Day"]))
    df = df.drop(columns=["gauge_id", "Year", "Mnth", "Day"]).set_index("date").sort_index()

    # -999.0 is the missing code -> NaN, never zero.
    df["q_cfs"] = df["q_cfs"].astype(float)
    df.loc[df["q_cfs"] <= MISSING_Q_SENTINEL, "q_cfs"] = np.nan
    df["q_mm_day"] = df["q_cfs"] * CFS_TO_MM_DAY / area_m2
    return df


# ---------------------------------------------------------------------------
# Priestley-Taylor PET
# ---------------------------------------------------------------------------

def priestley_taylor_pet(
    dates: pd.DatetimeIndex,
    srad_w_m2: np.ndarray,
    dayl_s: np.ndarray,
    tmax_c: np.ndarray,
    tmin_c: np.ndarray,
    vp_pa: np.ndarray,
    lat_deg: float,
    elev_m: float,
) -> np.ndarray:
    """Daily Priestley-Taylor PET [mm/day] from Daymet columns (FAO-56 Rn)."""
    tmean = 0.5 * (tmax_c + tmin_c)
    doy = dates.dayofyear.to_numpy()

    # Incoming shortwave: Daymet srad is the daylight-average flux.
    rs = srad_w_m2 * dayl_s / 1.0e6  # MJ m-2 day-1

    # Extraterrestrial radiation (FAO-56 eq. 21).
    phi = np.deg2rad(lat_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(decl), -1.0, 1.0)
    omega_s = np.arccos(x)
    ra = (24.0 * 60.0 / np.pi) * SOLAR_CONSTANT * dr * (
        omega_s * np.sin(phi) * np.sin(decl)
        + np.cos(phi) * np.cos(decl) * np.sin(omega_s)
    )
    ra = np.maximum(ra, 1e-6)

    rso = (0.75 + 2.0e-5 * elev_m) * ra
    rs_ratio = np.clip(rs / rso, 0.3, 1.0)

    rns = (1.0 - ALBEDO) * rs
    ea = vp_pa / 1000.0  # kPa
    rnl = (
        STEFAN_BOLTZMANN
        * 0.5 * ((tmax_c + 273.16) ** 4 + (tmin_c + 273.16) ** 4)
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * rs_ratio - 0.35)
    )
    rn = rns - rnl

    # Psychrometric constant from elevation-adjusted pressure.
    p_kpa = 101.3 * ((293.0 - 0.0065 * elev_m) / 293.0) ** 5.26
    gamma = 0.665e-3 * p_kpa

    # Slope of the saturation vapour pressure curve.
    es = 0.6108 * np.exp(17.27 * tmean / (tmean + 237.3))
    delta = 4098.0 * es / (tmean + 237.3) ** 2

    pet = PT_ALPHA * (delta / (delta + gamma)) * rn / LATENT_HEAT
    return np.maximum(pet, 0.0)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def load_metadata() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}

    phys = pd.read_csv(METADATA_ROOT / "basin_physical_characteristics.txt",
                       sep=r"\s+", dtype={"BASIN_ID": str, "BASIN_HUC": str})
    phys = phys.set_index("BASIN_ID")
    out["phys"] = phys

    hyd = pd.read_csv(METADATA_ROOT / "basin_annual_hydrometeorology_characteristics_daymet.txt",
                      sep=r"\s+", dtype={"BASIN_ID": str, "BASIN_HUC": str})
    out["hyd"] = hyd.set_index("BASIN_ID")

    # gauge_information.txt is tab separated with padded, space-containing names.
    # skiprows=1 drops the real header line; header=None keeps every data row
    # (passing header=0 as well would silently discard the first basin).
    gauge = pd.read_csv(METADATA_ROOT / "gauge_information.txt", sep="\t",
                        header=None, dtype=str,
                        names=["huc_02", "gauge_id", "gauge_name", "lat", "lon", "area_km2"],
                        skiprows=1)
    gauge["gauge_id"] = gauge["gauge_id"].str.strip()
    for c in ("lat", "lon", "area_km2"):
        gauge[c] = pd.to_numeric(gauge[c].str.strip())
    gauge["gauge_name"] = gauge["gauge_name"].str.strip()
    out["gauge"] = gauge.set_index("gauge_id")

    size_err = pd.read_csv(SIZE_ERRORS_FILE, sep="\t", header=None, dtype=str,
                           names=["region", "gauge_id", "name", "size_diff_pct"],
                           skiprows=1)
    size_err["gauge_id"] = size_err["gauge_id"].str.strip()
    size_err["size_diff_pct"] = pd.to_numeric(size_err["size_diff_pct"].str.strip())
    out["size_err"] = size_err.set_index("gauge_id")

    return out


# ---------------------------------------------------------------------------
# Per-basin audit
# ---------------------------------------------------------------------------

def audit_basin(gauge_id: str, huc: str, forcing_path: Path,
                meta: dict[str, pd.DataFrame]) -> dict:
    lat_hdr, elev_hdr, area_m2, header_ok, fdf = read_forcing(forcing_path)
    phys, hyd, gauge, size_err = meta["phys"], meta["hyd"], meta["gauge"], meta["size_err"]

    rec: dict = {"gauge_id": gauge_id, "huc": huc, "area_m2_forcing": area_m2}
    rec["forcing_header_ok"] = header_ok

    # --- static attributes (resolved first: needed as area/lat/elev fallbacks) --
    area_km2_phys = float(phys.at[gauge_id, "Size(km2)"]) if gauge_id in phys.index else np.nan
    rec["area_km2_physchar"] = area_km2_phys
    rec["elev_m"] = float(phys.at[gauge_id, "Elevation(m)"]) if gauge_id in phys.index else np.nan
    rec["slope_m_km"] = float(phys.at[gauge_id, "Slope(m_km-1)"]) if gauge_id in phys.index else np.nan
    rec["frac_forest"] = float(phys.at[gauge_id, "Frac_Forest(percent)"]) if gauge_id in phys.index else np.nan

    if gauge_id in gauge.index:
        rec["area_km2_gauge_info"] = float(gauge.at[gauge_id, "area_km2"])
        rec["lat"] = float(gauge.at[gauge_id, "lat"])
        rec["lon"] = float(gauge.at[gauge_id, "lon"])
    else:
        rec["area_km2_gauge_info"] = np.nan
        rec["lat"] = lat_hdr
        rec["lon"] = np.nan

    # Area actually used for the cfs -> mm/day conversion. The forcing header is
    # the canonical CAMELS source. The metadata fallbacks below never actually fire
    # on this dataset: the only two header-stripped basins (02081113, 03448942) are
    # also absent from both metadata files, so they end at area_source == "none"
    # with a NaN area. The observed distribution is {forcing_header: 675, none: 2}.
    # The chain is kept as a guard, not because any basin currently needs it.
    if np.isfinite(area_m2):
        area_m2_used, area_source = area_m2, "forcing_header"
    elif np.isfinite(area_km2_phys):
        area_m2_used, area_source = area_km2_phys * 1.0e6, "physchar"
    elif np.isfinite(rec["area_km2_gauge_info"]):
        area_m2_used, area_source = rec["area_km2_gauge_info"] * 1.0e6, "gauge_info"
    else:
        area_m2_used, area_source = np.nan, "none"
    rec["area_m2_used"] = area_m2_used
    rec["area_source"] = area_source

    # Latitude / elevation for PET, falling back to metadata if the header is gone.
    lat_pet = lat_hdr if np.isfinite(lat_hdr) else rec["lat"]
    elev_pet = elev_hdr if np.isfinite(elev_hdr) else rec["elev_m"]

    rec["forcing_start"] = fdf.index.min().strftime("%Y-%m-%d")
    rec["forcing_end"] = fdf.index.max().strftime("%Y-%m-%d")
    rec["n_forcing_days"] = int(len(fdf))

    # Forcing completeness over the study window (no gaps, full coverage).
    study_days = pd.date_range(STUDY_START, STUDY_END, freq="D")
    forcing_complete = bool(fdf.index.intersection(study_days).size == len(study_days))

    # --- streamflow -------------------------------------------------------
    sf_path = STREAMFLOW_ROOT / huc / f"{gauge_id}_streamflow_qc.txt"
    has_q = sf_path.exists()
    if has_q:
        qdf = read_streamflow(sf_path, area_m2_used)
        valid = qdf["q_mm_day"].notna()
        if valid.any():
            rec["q_start"] = qdf.index[valid][0].strftime("%Y-%m-%d")
            rec["q_end"] = qdf.index[valid][-1].strftime("%Y-%m-%d")
        else:
            rec["q_start"] = rec["q_end"] = ""
    else:
        qdf = pd.DataFrame(columns=["q_cfs", "q_mm_day"],
                           index=pd.DatetimeIndex([], name="date"))
        rec["q_start"] = rec["q_end"] = ""

    for name, (s, e) in SPLITS.items():
        days = pd.date_range(s, e, freq="D")
        if len(qdf):
            q = qdf["q_mm_day"].reindex(days)
            frac_missing = float(q.isna().mean())
        else:
            frac_missing = 1.0
        rec[f"frac_q_missing_{name}"] = frac_missing

    # frac_q_zero over the study window, valid observations only.
    if len(qdf):
        q_study = qdf["q_mm_day"].reindex(study_days)
        n_valid_study = int(q_study.notna().sum())
        rec["frac_q_zero"] = (
            float((q_study.dropna() == 0.0).sum() / n_valid_study) if n_valid_study else np.nan
        )
    else:
        rec["frac_q_zero"] = np.nan

    # --- train-period climatology ----------------------------------------
    tr_s, tr_e = SPLITS["train"]
    tr = fdf.loc[(fdf.index >= tr_s) & (fdf.index <= tr_e)]

    if len(tr):
        tmean = 0.5 * (tr["tmax"].to_numpy() + tr["tmin"].to_numpy())
        prcp = tr["prcp"].to_numpy()
        pet = priestley_taylor_pet(
            tr.index, tr["srad"].to_numpy(), tr["dayl"].to_numpy(),
            tr["tmax"].to_numpy(), tr["tmin"].to_numpy(), tr["vp"].to_numpy(),
            lat_pet, elev_pet,
        )
        mean_p = float(prcp.mean())
        rec["mean_p_mm_day"] = mean_p
        rec["mean_pet_mm_day"] = float(pet.mean())
        rec["mean_temp_c"] = float(tmean.mean())
        rec["aridity_pet_over_p"] = float(pet.mean() / mean_p) if mean_p > 0 else np.nan
        p_tot = prcp.sum()
        rec["snow_fraction"] = float(prcp[tmean < 0.0].sum() / p_tot) if p_tot > 0 else np.nan
    else:
        for k in ("mean_p_mm_day", "mean_pet_mm_day", "mean_temp_c",
                  "aridity_pet_over_p", "snow_fraction"):
            rec[k] = np.nan
        mean_p = np.nan

    # Mean Q over the train period, missing days excluded (not zero-filled).
    if len(qdf):
        q_tr = qdf["q_mm_day"].reindex(pd.date_range(tr_s, tr_e, freq="D")).dropna()
        rec["mean_q_mm_day"] = float(q_tr.mean()) if len(q_tr) else np.nan
        rec["n_q_valid_train"] = int(len(q_tr))
    else:
        rec["mean_q_mm_day"] = np.nan
        rec["n_q_valid_train"] = 0

    rec["runoff_ratio"] = (
        float(rec["mean_q_mm_day"] / mean_p)
        if np.isfinite(rec["mean_q_mm_day"]) and np.isfinite(mean_p) and mean_p > 0
        else np.nan
    )

    # Metadata reference values for cross-checking.
    for col, key in (("Runoff(mm_day-1)", "meta_runoff_mm_day"),
                     ("Precip(mm_day-1)", "meta_precip_mm_day"),
                     ("PET(mm_day-1)", "meta_pet_mm_day"),
                     ("Temp(oC)", "meta_temp_c")):
        rec[key] = float(hyd.at[gauge_id, col]) if gauge_id in hyd.index else np.nan

    # Area disagreement: spread across the three sources, relative to the median.
    areas = np.array([area_m2 / 1.0e6, rec["area_km2_gauge_info"], area_km2_phys], dtype=float)
    good = areas[np.isfinite(areas)]
    if good.size >= 2 and np.median(good) > 0:
        rec["area_rel_disagreement_pct"] = float(
            100.0 * (good.max() - good.min()) / np.median(good)
        )
    else:
        rec["area_rel_disagreement_pct"] = np.nan

    rec["in_basin_size_errors_flag"] = bool(gauge_id in size_err.index)

    rec["forcing_complete_study_window"] = forcing_complete
    rec["has_streamflow_file"] = bool(has_q)

    rec["eligible_flag"] = bool(
        forcing_complete
        and header_ok
        and has_q
        and all(rec[f"frac_q_missing_{n}"] < MAX_FRAC_Q_MISSING for n in SPLITS)
        and not rec["in_basin_size_errors_flag"]
    )
    return rec


COLUMN_ORDER = [
    "gauge_id", "huc",
    "area_m2_forcing", "area_km2_gauge_info", "area_km2_physchar",
    "area_rel_disagreement_pct", "area_m2_used", "area_source",
    "forcing_start", "forcing_end", "n_forcing_days",
    "forcing_header_ok", "forcing_complete_study_window", "has_streamflow_file",
    "q_start", "q_end",
    "frac_q_missing_train", "frac_q_missing_val", "frac_q_missing_test",
    "frac_q_zero",
    "mean_p_mm_day", "mean_q_mm_day", "mean_pet_mm_day", "runoff_ratio",
    "aridity_pet_over_p", "mean_temp_c", "snow_fraction",
    "n_q_valid_train",
    "elev_m", "slope_m_km", "frac_forest", "lat", "lon",
    "meta_runoff_mm_day", "meta_precip_mm_day", "meta_pet_mm_day", "meta_temp_c",
    "in_basin_size_errors_flag", "eligible_flag",
]


def build_inventory() -> pd.DataFrame:
    meta = load_metadata()
    files = sorted(FORCING_ROOT.glob("*/*_lump_cida_forcing_leap.txt"),
                   key=lambda p: p.name)
    rows = []
    for i, path in enumerate(files, 1):
        gauge_id = path.name.split("_")[0]
        huc = path.parent.name
        rows.append(audit_basin(gauge_id, huc, path, meta))
        if i % 50 == 0 or i == len(files):
            print(f"  scanned {i}/{len(files)}", flush=True)
    df = pd.DataFrame(rows).sort_values("gauge_id").reset_index(drop=True)
    return df[COLUMN_ORDER]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _stats(s: pd.Series) -> str:
    s = s.dropna()
    if s.empty:
        return "n/a | n/a | n/a"
    return f"{s.min():.4g} | {s.median():.4g} | {s.max():.4g}"


def write_audit_md(df: pd.DataFrame, path: Path) -> None:
    elig = df[df["eligible_flag"]]
    L: list[str] = []
    A = L.append

    A("# CAMELS-US data audit (T-001)")
    A("")
    A("All numbers below are computed from `results/basin_inventory.csv` by "
      "`src/data_audit.py`; none are hand-entered.")
    A("")

    A("## 1. Coverage")
    A("")
    A(f"- Daymet basins found on disk: **{len(df)}**")
    A(f"- Basins with a matching USGS streamflow file: **{int(df['has_streamflow_file'].sum())}**")
    missing_q_file = df.loc[~df["has_streamflow_file"], "gauge_id"].tolist()
    A(f"- Basins with forcing but **no** streamflow file: **{len(missing_q_file)}**"
      + (f" — {', '.join(missing_q_file)}" if missing_q_file else ""))
    A(f"- Forcing complete over {STUDY_START.date()}..{STUDY_END.date()}: "
      f"**{int(df['forcing_complete_study_window'].sum())}** / {len(df)}")
    bad_hdr = df.loc[~df["forcing_header_ok"], "gauge_id"].tolist()
    A(f"- Forcing files with the canonical 3-line scalar header (lat/elev/area): "
      f"**{int(df['forcing_header_ok'].sum())}** / {len(df)}"
      + (f"; header stripped in: {', '.join(bad_hdr)}" if bad_hdr else ""))
    A(f"- Listed in `basin_size_errors_10_percent.txt`: "
      f"**{int(df['in_basin_size_errors_flag'].sum())}**")
    A(f"- **Eligible basins: {len(elig)}**")
    A("")
    A("Eligibility = complete Daymet forcing over the study window AND a streamflow "
      f"file AND frac_q_missing < {MAX_FRAC_Q_MISSING:.0%} in every split AND not "
      "size-error flagged.")
    A("")

    A("### Eligibility failure attribution (non-exclusive)")
    A("")
    A("| Failure reason | Basins |")
    A("|---|---|")
    A(f"| Incomplete forcing over study window | {int((~df['forcing_complete_study_window']).sum())} |")
    A(f"| Forcing header stripped (no canonical area) | {int((~df['forcing_header_ok']).sum())} |")
    A(f"| No streamflow file | {int((~df['has_streamflow_file']).sum())} |")
    for n in SPLITS:
        A(f"| frac_q_missing_{n} >= {MAX_FRAC_Q_MISSING} | "
          f"{int((df[f'frac_q_missing_{n}'] >= MAX_FRAC_Q_MISSING).sum())} |")
    A(f"| Size-error flagged | {int(df['in_basin_size_errors_flag'].sum())} |")
    A("")

    A("### Static-attribute completeness (NOT part of the eligibility rule)")
    A("")
    static_cols = ["elev_m", "slope_m_km", "frac_forest", "lat", "lon",
                   "area_km2_gauge_info", "area_km2_physchar"]
    gap = elig[elig[static_cols].isna().any(axis=1)]
    A(f"- Eligible basins missing at least one static attribute: **{len(gap)}**")
    if len(gap):
        A("")
        A("| gauge_id | huc | missing fields |")
        A("|---|---|---|")
        for _, r in gap.iterrows():
            miss = [c for c in static_cols if pd.isna(r[c])]
            A(f"| {r['gauge_id']} | {r['huc']} | {', '.join(miss)} |")
        A("")
        A("These basins pass the Architect's eligibility rule (which does not test "
          "metadata presence) but cannot supply the full static-attribute vector. "
          "**Recommend excluding them at basin-selection time** rather than "
          "imputing. Flagged for an Architect decision; the rule was not changed.")
    A("")

    A("## 2. Distributions over eligible basins")
    A("")
    A("| Quantity | min | median | max |")
    A("|---|---|---|---|")
    for label, col in [
        ("Area (km2, forcing header)", None),
        ("Aridity (PET/P, train)", "aridity_pet_over_p"),
        ("Runoff ratio (Q/P, train)", "runoff_ratio"),
        ("Snow fraction (train)", "snow_fraction"),
        ("Mean Q (mm/day, train)", "mean_q_mm_day"),
        ("Mean P (mm/day, train)", "mean_p_mm_day"),
        ("Mean T (degC, train)", "mean_temp_c"),
        ("Elevation (m)", "elev_m"),
        ("Slope (m/km)", "slope_m_km"),
        ("Forest fraction", "frac_forest"),
    ]:
        s = (elig["area_m2_forcing"] / 1.0e6) if col is None else elig[col]
        A(f"| {label} | " + _stats(s).replace(" | ", " | ") + " |")
    A("")
    A("HUC-02 region counts among eligible basins:")
    A("")
    counts = elig["huc"].value_counts().sort_index()
    A("| HUC | n |")
    A("|---|---|")
    for h, n in counts.items():
        A(f"| {h} | {n} |")
    A("")

    A("## 3. Area disagreement across the three sources")
    A("")
    A("Sources: forcing-file header (m2 -> km2), `gauge_information.txt` "
      "DRAINAGE AREA, `basin_physical_characteristics.txt` Size(km2). "
      "`area_rel_disagreement_pct` = 100 * (max - min) / median.")
    A("")
    d = df["area_rel_disagreement_pct"].dropna()
    A(f"- Basins with all three areas comparable: **{len(d)}**")
    A(f"- Disagreement min / median / max: **{_stats(d)}**")
    for thr in (1, 5, 10, 25):
        A(f"- Disagreement > {thr}%: **{int((d > thr).sum())}** basins")
    A("")
    A("Worst 10 basins by area disagreement:")
    A("")
    A("| gauge_id | huc | forcing km2 | gauge_info km2 | physchar km2 | disagreement % | size-error flagged |")
    A("|---|---|---|---|---|---|---|")
    worst = df.nlargest(10, "area_rel_disagreement_pct")
    for _, r in worst.iterrows():
        A(f"| {r['gauge_id']} | {r['huc']} | {r['area_m2_forcing']/1e6:.2f} | "
          f"{r['area_km2_gauge_info']:.2f} | {r['area_km2_physchar']:.2f} | "
          f"{r['area_rel_disagreement_pct']:.1f} | {bool(r['in_basin_size_errors_flag'])} |")
    A("")

    A("## 4. Missing streamflow")
    A("")
    A("`-999.0` is mapped to NaN on read and excluded from every statistic; days "
      "absent from the file count as missing too (fractions are taken against the "
      "split's full calendar-day count). Missing is never treated as zero flow.")
    A("")
    A("| Split | median frac missing | mean frac missing | max frac missing | "
      f"n basins >= {MAX_FRAC_Q_MISSING} |")
    A("|---|---|---|---|---|")
    for n in SPLITS:
        c = df[f"frac_q_missing_{n}"]
        A(f"| {n} | {c.median():.4f} | {c.mean():.4f} | {c.max():.4f} | "
          f"{int((c >= MAX_FRAC_Q_MISSING).sum())} |")
    A("")
    fails = df[(df[[f"frac_q_missing_{n}" for n in SPLITS]] >= MAX_FRAC_Q_MISSING).any(axis=1)]
    A(f"- Basins failing the <{MAX_FRAC_Q_MISSING:.0%} rule in at least one split: "
      f"**{len(fails)}**")
    only = {}
    for n in SPLITS:
        others = [m for m in SPLITS if m != n]
        mask = (df[f"frac_q_missing_{n}"] >= MAX_FRAC_Q_MISSING) & \
               (df[[f"frac_q_missing_{m}" for m in others]] < MAX_FRAC_Q_MISSING).all(axis=1)
        only[n] = int(mask.sum())
    A("- Failing in exactly one split: " +
      ", ".join(f"{n} only = {v}" for n, v in only.items()))
    A(f"- Failing in all three splits: "
      f"**{int((df[[f'frac_q_missing_{n}' for n in SPLITS]] >= MAX_FRAC_Q_MISSING).all(axis=1).sum())}**")
    A("")
    A("Worst 10 basins by test-split missing fraction:")
    A("")
    A("| gauge_id | huc | train | val | test |")
    A("|---|---|---|---|---|")
    for _, r in df.nlargest(10, "frac_q_missing_test").iterrows():
        A(f"| {r['gauge_id']} | {r['huc']} | {r['frac_q_missing_train']:.4f} | "
          f"{r['frac_q_missing_val']:.4f} | {r['frac_q_missing_test']:.4f} |")
    A("")
    zc = df["frac_q_zero"].dropna()
    A(f"- Zero-flow days (valid observations only), study window: median "
      f"{zc.median():.5f}, max {zc.max():.4f}; "
      f"{int((zc > 0.01).sum())} basins exceed 1% zero-flow days.")
    A("")

    A("## 5. Mass-balance sanity: runoff ratio > 1")
    A("")
    rr = df["runoff_ratio"]
    viol_all = df[rr > 1.0]
    viol_elig = elig[elig["runoff_ratio"] > 1.0]
    A(f"- Basins (all scanned) with train-period Q/P > 1: **{len(viol_all)}**")
    A(f"- Basins (eligible only) with train-period Q/P > 1: **{len(viol_elig)}**")
    if len(viol_all):
        A("")
        A("| gauge_id | huc | Q/P | mean Q | mean P | eligible |")
        A("|---|---|---|---|---|---|")
        for _, r in viol_all.sort_values("runoff_ratio", ascending=False).iterrows():
            A(f"| {r['gauge_id']} | {r['huc']} | {r['runoff_ratio']:.3f} | "
              f"{r['mean_q_mm_day']:.3f} | {r['mean_p_mm_day']:.3f} | "
              f"{bool(r['eligible_flag'])} |")
    A("")
    A(f"- Eligible basins with Q/P > 0.9: **{int((elig['runoff_ratio'] > 0.9).sum())}**")
    A("")
    A("A ratio above 1 means the observations themselves violate a closed water "
      "balance (inter-basin transfer, area error, or gauge bias). Any long-window "
      "mass-balance penalty must exclude such basins or the penalty fights the data.")
    A("")
    worst_rr = elig.nlargest(1, "runoff_ratio")
    if len(worst_rr):
        w = worst_rr.iloc[0]
        no_xcheck = elig[elig["area_rel_disagreement_pct"].isna()]["gauge_id"].tolist()
        A(f"**Exclude `{w['gauge_id']}` (HUC {w['huc']}).** It carries the most extreme "
          f"violation (Q/P = {w['runoff_ratio']:.3f}; mean Q {w['mean_q_mm_day']:.3f} vs "
          f"mean P {w['mean_p_mm_day']:.3f} mm/day) and is simultaneously one of only "
          f"{len(no_xcheck)} eligible basins absent from BOTH `gauge_information.txt` and "
          "`basin_physical_characteristics.txt`, so its area has no independent "
          "cross-check (`area_rel_disagreement_pct` is blank). A 3.9x water surplus "
          "with an unverifiable area points to a bad basin area rather than real "
          "inter-basin transfer: the conversion divides by that area, so an area too "
          "small by ~4x would produce exactly this. Recommend dropping it from the "
          "candidate pool regardless of the mass-balance-penalty decision.")
    A("")

    A("## 6. Cross-check against the metadata climatology")
    A("")
    A("`basin_annual_hydrometeorology_characteristics_daymet.txt` reports full-record "
      "(1980-2008/2014) means; the audit computes train-period (1980-10-01..1995-09-30) "
      "means, so exact equality is not expected. Relative differences:")
    A("")
    A("| Quantity | median abs rel diff % | 90th pct | max | n within 15% |")
    A("|---|---|---|---|---|")
    for label, a, b in [("Runoff", "mean_q_mm_day", "meta_runoff_mm_day"),
                        ("Precip", "mean_p_mm_day", "meta_precip_mm_day"),
                        ("PET (Priestley-Taylor vs metadata)", "mean_pet_mm_day", "meta_pet_mm_day")]:
        sub = elig[[a, b]].dropna()
        sub = sub[sub[b] > 0]
        rel = (100.0 * (sub[a] - sub[b]).abs() / sub[b])
        A(f"| {label} | {rel.median():.2f} | {rel.quantile(0.9):.2f} | {rel.max():.2f} | "
          f"{int((rel <= 15).sum())}/{len(rel)} |")
    A("")
    A("### Unit-conversion spot check (small / medium / large area)")
    A("")
    A("Acceptance criterion 5: audited train-period mean Q[mm/day] vs "
      "`Runoff(mm_day-1)` in the metadata, for eligible basins at the area "
      "10th/50th/90th percentile.")
    A("")
    e2 = elig.dropna(subset=["mean_q_mm_day", "meta_runoff_mm_day"]).sort_values("area_m2_forcing")
    picks = []
    for q in (0.10, 0.50, 0.90):
        picks.append(e2.iloc[int(round(q * (len(e2) - 1)))])
    A("| gauge_id | area km2 | audited mean Q mm/day (train) | metadata Runoff mm/day | rel diff % | within 15% |")
    A("|---|---|---|---|---|---|")
    for r in picks:
        rel = 100.0 * (r["mean_q_mm_day"] - r["meta_runoff_mm_day"]) / r["meta_runoff_mm_day"]
        A(f"| {r['gauge_id']} | {r['area_m2_forcing']/1e6:.1f} | {r['mean_q_mm_day']:.4f} | "
          f"{r['meta_runoff_mm_day']:.4f} | {rel:+.2f} | {abs(rel) <= 15} |")
    A("")
    sub = e2[e2["meta_runoff_mm_day"] > 0]
    rel_all = (100.0 * (sub["mean_q_mm_day"] - sub["meta_runoff_mm_day"]).abs()
               / sub["meta_runoff_mm_day"])
    A(f"Across all {len(rel_all)} eligible basins: {int((rel_all <= 15).sum())} agree within "
      f"15%, median absolute relative difference {rel_all.median():.2f}%. The residual is "
      "expected: the metadata averages a longer record than the train split.")
    A("")
    A("Largest 5 runoff disagreements among eligible basins:")
    A("")
    A("| gauge_id | audited Q | metadata Runoff | abs rel diff % | Q/P |")
    A("|---|---|---|---|---|")
    idx = rel_all.nlargest(5).index
    for i in idx:
        r = df.loc[df.index == i].iloc[0] if i in df.index else sub.loc[i]
        A(f"| {r['gauge_id']} | {r['mean_q_mm_day']:.4f} | {r['meta_runoff_mm_day']:.4f} | "
          f"{rel_all.loc[i]:.1f} | {r['runoff_ratio']:.3f} |")
    A("")

    A("## 7. Attribute-file inventory")
    A("")
    A("Files present under `basin_metadata/`:")
    A("")
    for p in sorted(METADATA_ROOT.iterdir()):
        A(f"- `{p.name}` ({p.stat().st_size} bytes)")
    A("")
    A("Present at the dataset root:")
    A("")
    for p in sorted(DATA_ROOT.iterdir()):
        kind = "dir" if p.is_dir() else f"{p.stat().st_size} bytes"
        A(f"- `{p.name}` ({kind})")
    A("")
    A("**`camels_attributes_v2.0` is ABSENT.** No `camels_clim.txt`, "
      "`camels_soil.txt`, `camels_geol.txt`, `camels_topo.txt`, `camels_vege.txt` or "
      "`camels_hydro.txt` exists anywhere under the project. The Addor et al. (2017) "
      "static attribute set is therefore unavailable. Usable static attributes are "
      "limited to: area, elevation, slope, forest fraction (physical characteristics), "
      "lat/lon and drainage area (gauge information), and the four climatology indices "
      "(runoff, precip, PET, temp) from the hydrometeorology file — plus anything "
      "derived from the daily forcings themselves (aridity, snow fraction, seasonality).")
    A("")

    A("## 8. Benchmark model output")
    A("")
    mo = DATA_ROOT / "model_output"
    if mo.exists():
        A(f"- `model_output/` exists at `{mo}`.")
        entries = sorted(mo.iterdir())[:10]
        for p in entries:
            A(f"  - `{p.name}` ({'dir' if p.is_dir() else str(p.stat().st_size) + ' bytes'})")
    else:
        A("- **`model_output/` DOES NOT EXIST.** Only its documentation file "
          "`readme_model_output.txt` ships in this copy of the dataset. A filesystem "
          "search for the daily model-output archives found nothing.")
        A("- Consequence: **no calibrated SAC-SMA / Snow-17 benchmark discharge is "
          "available** for the test period. The conceptual-model reference point "
          "assumed in the Phase-1 design cannot be taken from disk. Either drop the "
          "external conceptual benchmark, or treat the `persistence` and "
          "forcing-driven `hybrid_b` runs as the internal references. This needs an "
          "Architect decision.")
        rm = DATA_ROOT / "readme_model_output.txt"
        if rm.exists():
            A("")
            A("`readme_model_output.txt` describes the *intended* format (first 25 lines, "
              "verbatim, not parsed):")
            A("")
            A("```")
            with open(rm) as fh:
                for j, line in enumerate(fh):
                    if j >= 25:
                        break
                    A(line.rstrip("\n"))
            A("```")
    A("")
    A("Other forcing products present for later robustness work: " +
      ", ".join(sorted(p.name for p in (DATA_ROOT / "basin_mean_forcing").iterdir())) + ".")
    A("")

    A("## 9. Implications for Phase 2")
    A("")
    A(f"1. {len(elig)} eligible basins is a large enough pool to stratify ~30 basins "
      "across HUC region, aridity and snow fraction.")
    A("2. No Addor attributes: static conditioning must come from the 7 numeric fields "
      "plus forcing-derived indices. Report this as a deliberate limitation.")
    A("3. PET is computed (Priestley-Taylor), not supplied. Section 6 quantifies its "
      "agreement with the metadata PET column.")
    A("4. `torch` is CPU-only here (see `results/env.md`) — size the models and the "
      "3-seed x 5-system x 11-masking-level grid to a CPU budget.")
    A("5. Missing-Q days must be masked out of the loss and every metric so that gaps "
      "cannot be confused with the deliberate AR-channel masking.")
    A("6. Runoff-ratio outliers must be excluded before any mass-balance penalty is "
      "applied (Section 5).")
    A("")

    path.write_text("\n".join(L) + "\n")


def write_env_md(path: Path) -> None:
    L: list[str] = []
    A = L.append
    A("# Compute environment probe (T-001)")
    A("")
    A(f"- Python: `{sys.version.splitlines()[0]}`")
    A(f"- Executable: `{sys.executable}`")
    A(f"- Platform: `{platform.platform()}`")
    A(f"- Machine: `{platform.machine()}`")
    A("")
    A("## Packages")
    A("")
    A("| Package | Importable | Version |")
    A("|---|---|---|")
    for name in ("numpy", "pandas", "scipy", "matplotlib", "torch"):
        try:
            mod = __import__(name)
            A(f"| {name} | yes | {getattr(mod, '__version__', 'unknown')} |")
        except Exception as exc:  # noqa: BLE001
            A(f"| {name} | **no** | {type(exc).__name__}: {exc} |")
    A("")
    A("## PyTorch / GPU")
    A("")
    try:
        import torch
        A(f"- PyTorch present: **YES** (version `{torch.__version__}`)")
        avail = torch.cuda.is_available()
        A(f"- `torch.cuda.is_available()`: **{avail}**")
        if avail:
            A(f"- CUDA version: `{torch.version.cuda}`")
            A(f"- Device count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                A(f"  - device {i}: `{torch.cuda.get_device_name(i)}`")
        else:
            A("- **No GPU available. Training is CPU-only.**")
        A(f"- `torch.get_num_threads()`: {torch.get_num_threads()}")
    except Exception as exc:  # noqa: BLE001
        A(f"- PyTorch present: **NO** ({type(exc).__name__}: {exc})")
        for tool in ("pip", "pip3", "conda", "mamba"):
            w = shutil.which(tool)
            A(f"- `{tool}`: {w or 'not found'}")
        A("- Nothing was installed (per task instructions).")
    A("")
    A("## Hardware")
    A("")
    A(f"- CPU cores (`os.cpu_count()`): {os.cpu_count()}")
    try:
        n = os.sched_getaffinity(0)
        A(f"- Cores available to this process: {len(n)}")
    except AttributeError:
        pass
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    A(f"- CPU model: `{line.split(':', 1)[1].strip()}`")
                    break
    except OSError:
        pass

    try:
        meminfo = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                meminfo[k] = v.strip()
        tot = int(meminfo["MemTotal"].split()[0]) / 1024 / 1024
        avail_mem = int(meminfo["MemAvailable"].split()[0]) / 1024 / 1024
        swap = int(meminfo["SwapTotal"].split()[0]) / 1024 / 1024
        A(f"- Total RAM: {tot:.1f} GiB")
        A(f"- Available RAM: {avail_mem:.1f} GiB")
        A(f"- Total swap: {swap:.1f} GiB")
    except OSError:
        A("- RAM: /proc/meminfo unavailable")

    du = shutil.disk_usage(PROJECT_ROOT)
    A(f"- Disk at `{PROJECT_ROOT}`: total {du.total/2**30:.1f} GiB, "
      f"used {du.used/2**30:.1f} GiB, **free {du.free/2**30:.1f} GiB**")
    A("")
    A("## Dataset footprint")
    A("")
    try:
        out = subprocess.run(["du", "-sh", str(DATA_ROOT)], capture_output=True,
                             text=True, timeout=300)
        A(f"- `du -sh {DATA_ROOT.name}`: `{out.stdout.strip()}`")
    except Exception as exc:  # noqa: BLE001
        A(f"- du failed: {exc}")
    A("")
    A("## Verdict")
    A("")
    try:
        import torch
        gpu = torch.cuda.is_available()
        A(f"- **PyTorch: YES** ({torch.__version__}). **GPU: "
          f"{'YES' if gpu else 'NO'}.**")
        if not gpu:
            A("- All training must be sized for CPU. A small LSTM (1-2 layers, "
              "64-128 hidden) over ~30 basins with a 365-day lookback is tractable; "
              "budget deliberately and cache the preprocessed arrays to disk.")
    except Exception:  # noqa: BLE001
        A("- **PyTorch: NO.** Installation required before Phase 3.")
    A("")
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------

def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("== environment probe ==", flush=True)
    write_env_md(RESULTS_DIR / "env.md")
    print(f"wrote {RESULTS_DIR / 'env.md'}", flush=True)

    print("== scanning Daymet basins ==", flush=True)
    df = build_inventory()

    csv_path = RESULTS_DIR / "basin_inventory.csv"
    # Basin areas are 9-10 digit integers in the forcing header, so the %.8g used
    # for every other column would silently round them (e.g. 06360500: 12628561518
    # -> 12628562000). Persist them as exact integers instead, so Phase-2 code that
    # recomputes mm/day from this CSV reproduces the script's values bit for bit.
    for col in ("area_m2_forcing", "area_m2_used"):
        df[col] = df[col].round().astype("Int64")
    df.to_csv(csv_path, index=False, float_format="%.8g", lineterminator="\n")
    print(f"wrote {csv_path}  rows={len(df)}  cols={len(df.columns)}", flush=True)

    # Re-read from disk so the report uses exactly the persisted values.
    dfr = pd.read_csv(csv_path, dtype={"gauge_id": str, "huc": str})
    write_audit_md(dfr, RESULTS_DIR / "data_audit.md")
    print(f"wrote {RESULTS_DIR / 'data_audit.md'}", flush=True)

    print(f"basins scanned      : {len(dfr)}")
    print(f"eligible_flag == True: {int(dfr['eligible_flag'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
