# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Priestley-Taylor PET, extracted verbatim from the T-001 audited implementation.

Identical code to `src/data_audit.py:priestley_taylor_pet`, whose output was validated
in T-001 against the PET column of
`basin_annual_hydrometeorology_characteristics_daymet.txt` (median agreement 3.80%
over eligible basins). Kept as a copy rather than imported so that the pipeline does
not depend on the audit script, and covered by an equivalence test in
`tests/test_pipeline.py` that asserts the two implementations agree bit-for-bit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PT_ALPHA = 1.26
ALBEDO = 0.23
LATENT_HEAT = 2.45           # MJ kg-1
STEFAN_BOLTZMANN = 4.903e-9  # MJ K-4 m-2 day-1
SOLAR_CONSTANT = 0.0820      # MJ m-2 min-1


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
