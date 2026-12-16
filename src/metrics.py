# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""§(j) evaluation metrics on A18 daily series (T-015). PURE functions.

Every function here operates on 1-D numpy arrays representing the A18 daily test
series of one basin under one condition (contiguous calendar days, position-269
window predictions). No I/O, no torch, no pipeline imports — the module is
side-effect-free so the analysis stage can be re-run freely and the functions can
be unit-tested on tiny hand-computed arrays (tests/test_evaluation.py).

Provenance discipline: quantities that MUST come from the train split (POD/FAR
exceedance thresholds) are passed in as `Threshold` objects carrying their
provenance, and the metric asserts provenance == "train" — recomputing a
threshold from test data is a bug this module refuses to hide.

Operationalizations pinned here (documented per T-015; residual ambiguities were
escalated to the Architect rather than resolved silently — see the peak-timing
docstring):
  * log-NSE per amendment A15: NSE on ln(Q + 0.01), Q in mm/day, identical
    transform for observations and predictions.
  * FHV: percent bias over the days where the OBSERVED flow lies in its top 2%
    (Yilmaz-style high-segment volume bias, day-selection by observations only).
  * Peak timing: per water year, |argmax(sim) − argmax(obs)| in days, averaged
    over qualifying water years.
  * Recession violations: day pairs (t−1, t) with P_t = 0 and T_t < 0; the rate
    is reported WITH its qualifying-day count (§j: never a rate without its
    denominator).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LOG_EPS = 0.01  # mm/day; amendment A15 (ln(Q + 0.01))

# A20: a "constant" series is NOT reliably detectable with `std() == 0`.
# numpy's two-pass std on a long array leaves rounding noise: for a 3652-day
# series (the A18 test length) np.full(3652, x).std() is 4.44e-16, not 0. An
# exact test therefore lets a degenerate series through and reports r and alpha
# of order 1e-16 — noise formatted as a measurement. Degeneracy is tested on
# the exact value spread first (min == max is exact and free of that noise),
# then on a scale-relative floor for series that are constant only to within
# accumulated rounding.
DEGENERATE_REL_TOL = 1e-12


def _is_degenerate(x: np.ndarray) -> bool:
    """True when x carries no usable variance (A20)."""
    if float(x.min()) == float(x.max()):
        return True
    scale = max(abs(float(x.mean())), float(np.abs(x).max()))
    return scale > 0.0 and float(x.std()) <= DEGENERATE_REL_TOL * scale


def _check(obs: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    if obs.shape != sim.shape or obs.ndim != 1:
        raise ValueError(f"obs/sim must be equal-length 1-D, got {obs.shape} "
                         f"vs {sim.shape}")
    if not (np.isfinite(obs).all() and np.isfinite(sim).all()):
        raise ValueError("non-finite values in metric input (the A18 test series "
                         "is gap-free by selection; a NaN here is a bug)")
    return obs, sim


# --------------------------------------------------------------------------- #
# Predictive
# --------------------------------------------------------------------------- #


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    obs, sim = _check(obs, sim)
    denom = ((obs - obs.mean()) ** 2).sum()
    if denom <= 0:
        raise ValueError("NSE undefined: observed series has zero variance")
    return float(1.0 - ((sim - obs) ** 2).sum() / denom)


def kge(obs: np.ndarray, sim: np.ndarray) -> dict:
    """Gupta et al. (2009): KGE = 1 − sqrt((r−1)² + (α−1)² + (β−1)²);
    components reported (r correlation, α = σ_sim/σ_obs, β = μ_sim/μ_obs).

    Amendment A20 (degenerate simulations). The two zero-variance cases are
    NOT symmetric and are treated differently:

      * σ_obs = 0 — a pathology of the DATA. The A18 series is gap-free by
        selection and a basin with a flat decade of observed discharge would
        invalidate the unit, so this stays a hard error, matching `nse`.
    Degeneracy is decided by `_is_degenerate`, not by `std() == 0`: at the A18
    series length the latter misses a constant series by ~4e-16 and reports
    rounding noise as r and alpha.

      * σ_sim = 0 — a legitimate PREDICTION. Under heavy masking the
        `persistence` baseline carries forward nothing and falls back to a
        constant per-basin train mean; a constant series is exactly what that
        baseline is supposed to produce there. Its r and α are genuinely
        undefined (r is 0/0, α is 0), so they are reported as NaN rather than
        invented, and KGE — which is a function of both — is NaN with them.
        β = μ_sim/μ_obs remains well defined and is still reported.

    `kge_defined` accompanies every result so a consumer can count the
    undefined units instead of silently averaging over NaN. Per the §(j)
    denominator discipline, any aggregate over KGE must report that count.
    """
    obs, sim = _check(obs, sim)
    if _is_degenerate(obs):
        raise ValueError("KGE undefined: observed series has zero variance")
    if obs.mean() == 0:
        raise ValueError("KGE undefined: zero-mean observations")
    beta = float(sim.mean() / obs.mean())
    if _is_degenerate(sim):
        # A20: degenerate-by-design simulation; do not invent r or alpha.
        return {"kge": float("nan"), "r": float("nan"),
                "alpha": float("nan"), "beta": beta, "kge_defined": False}
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(sim.std() / obs.std())
    return {
        "kge": float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2
                                   + (beta - 1) ** 2)),
        "r": r, "alpha": alpha, "beta": beta, "kge_defined": True,
    }


def rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    obs, sim = _check(obs, sim)
    return float(np.sqrt(((sim - obs) ** 2).mean()))


def log_nse(obs: np.ndarray, sim: np.ndarray, eps: float = LOG_EPS) -> float:
    """A15: NSE on ln(Q + eps), eps = 0.01 mm/day, identically transformed."""
    obs, sim = _check(obs, sim)
    if (obs < 0).any() or (sim < 0).any():
        raise ValueError("negative flow in log-NSE input")
    return nse(np.log(obs + eps), np.log(sim + eps))


# --------------------------------------------------------------------------- #
# Flood-relevant
# --------------------------------------------------------------------------- #


def water_year_ids(dates: np.ndarray) -> np.ndarray:
    """Water-year label per day (WY n runs Oct 1 of n−1 through Sep 30 of n)."""
    d = np.asarray(dates, dtype="datetime64[D]")
    years = d.astype("datetime64[Y]").astype(int) + 1970
    months = (d.astype("datetime64[M]").astype(int) % 12) + 1
    return years + (months >= 10)


def peak_timing_error(obs: np.ndarray, sim: np.ndarray, wy: np.ndarray,
                      min_days: int = 360) -> dict:
    """Mean absolute lag (days) between the annual maxima of sim and obs.

    Per water year present in the series: |argmax(sim) − argmax(obs)| in days,
    averaged over qualifying years. Two operationalization choices are pinned
    here and were ESCALATED to the Architect at T-015 (they are conventional but
    were not in the frozen text):
      * ties in argmax take the FIRST occurrence (numpy argmax semantics);
      * only water years with >= min_days evaluated days qualify (default 360),
        which excludes the partial first water year created by the A18 269-day
        exclusion and any partial trailing year, so a spurious "annual maximum"
        of a fragment never enters the metric.

    Amendment A20, ruling 6 (whole-series degenerate simulation). A constant
    series has no peak: `np.argmax` still returns index 0 by tie-break
    convention, and reporting `|0 - argmax(obs)|` would print a number that
    looks measured but carries no information about timing. If
    `_is_degenerate(sim)` holds for the WHOLE series, the function returns
    NaN / `peak_defined: False` instead of a fabricated lag. The test is
    deliberately on the WHOLE series and not per water year: the A20 audit of
    the 897 already-completed units proves none is whole-series degenerate, so
    this preserves those units' recorded values bit-for-bit, whereas a
    per-year test would silently redefine what already-recorded units mean. A
    series that is only partially masked and varies overall has a genuine
    annual maximum even in years where that year's window happens to be flat;
    measuring its lag there is legitimate, so per-year degeneracy is not
    tested. The `min_days` hard error (a data/window pathology, unrelated to
    degeneracy) is unchanged.
    """
    obs, sim = _check(obs, sim)
    wy = np.asarray(wy)
    if wy.shape != obs.shape:
        raise ValueError("water-year ids must align with the series")
    if _is_degenerate(sim):
        return {"mean_abs_lag_days": float("nan"), "n_years": 0, "years": [],
                "peak_defined": False}
    lags = []
    years_used = []
    for y in np.unique(wy):
        sel = wy == y
        if sel.sum() < min_days:
            continue
        lags.append(abs(int(np.argmax(sim[sel])) - int(np.argmax(obs[sel]))))
        years_used.append(int(y))
    if not lags:
        raise ValueError("no water year meets the min_days requirement")
    return {"mean_abs_lag_days": float(np.mean(lags)),
            "n_years": len(lags), "years": years_used, "peak_defined": True}


def fhv(obs: np.ndarray, sim: np.ndarray, top_frac: float = 0.02) -> float:
    """Percent bias over the observed top-`top_frac` flow days (FHV)."""
    obs, sim = _check(obs, sim)
    thr = np.quantile(obs, 1.0 - top_frac)
    sel = obs >= thr
    if not sel.any() or obs[sel].sum() <= 0:
        raise ValueError("FHV undefined on this series")
    return float(100.0 * (sim[sel].sum() - obs[sel].sum()) / obs[sel].sum())


@dataclass(frozen=True)
class Threshold:
    """An exceedance threshold with provenance. §(j): thresholds come from the
    TRAIN split; pod_far refuses anything else."""
    value: float
    provenance: str  # must be "train"


def pod_far(obs: np.ndarray, sim: np.ndarray, threshold: Threshold) -> dict:
    if threshold.provenance != "train":
        raise ValueError(
            f"exceedance threshold has provenance {threshold.provenance!r}; "
            "§(j) requires train-split thresholds — refusing")
    obs, sim = _check(obs, sim)
    event = obs > threshold.value
    pred = sim > threshold.value
    hits = int((event & pred).sum())
    misses = int((event & ~pred).sum())
    false_alarms = int((~event & pred).sum())
    pod = hits / (hits + misses) if (hits + misses) > 0 else float("nan")
    far = (false_alarms / (false_alarms + hits)
           if (false_alarms + hits) > 0 else float("nan"))
    return {"pod": pod, "far": far, "n_events": hits + misses,
            "n_predicted": false_alarms + hits}


# --------------------------------------------------------------------------- #
# Physical consistency (identical for every system, §j)
# --------------------------------------------------------------------------- #


def cumulative_ratio(sim: np.ndarray, prcp: np.ndarray) -> float:
    sim = np.asarray(sim, dtype=np.float64)
    prcp = np.asarray(prcp, dtype=np.float64)
    if prcp.sum() <= 0:
        raise ValueError("cumulative ratio undefined: no precipitation")
    return float(sim.sum() / prcp.sum())


def negative_count(sim: np.ndarray) -> int:
    return int((np.asarray(sim) < 0).sum())


def recession_violations(sim: np.ndarray, prcp: np.ndarray,
                         tmean: np.ndarray) -> dict:
    """Rate of Q̂_t > Q̂_{t−1} on days with P_t = 0 and T_t < 0, WITH its
    qualifying-day count (§j: the denominator is part of the metric). The series
    must be contiguous daily values (A18 guarantees this)."""
    sim = np.asarray(sim, dtype=np.float64)
    prcp = np.asarray(prcp, dtype=np.float64)
    tmean = np.asarray(tmean, dtype=np.float64)
    qual = (prcp[1:] == 0.0) & (tmean[1:] < 0.0)
    n_qual = int(qual.sum())
    if n_qual == 0:
        return {"rate": float("nan"), "n_qualifying": 0, "n_violations": 0}
    rises = sim[1:] > sim[:-1]
    n_viol = int((rises & qual).sum())
    return {"rate": n_viol / n_qual, "n_qualifying": n_qual,
            "n_violations": n_viol}


# --------------------------------------------------------------------------- #
# A15 curve summaries (consumed by the analysis stage, never by evaluate_test)
# --------------------------------------------------------------------------- #


def degradation_slope(p_levels: np.ndarray, values: np.ndarray) -> float:
    """OLS slope of `values` on p across the 11-level grid (A1.8/A15)."""
    p = np.asarray(p_levels, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if p.shape != v.shape or len(p) != 11:
        raise ValueError("slope is defined on the 11-level grid")
    pc = p - p.mean()
    return float((pc * (v - v.mean())).sum() / (pc ** 2).sum())


def degradation_auc(p_levels: np.ndarray, values: np.ndarray) -> float:
    """Trapezoidal AUC over p ∈ [0, 1], endpoints included, no smoothing
    (A1.8): equally spaced 11-point grid required."""
    p = np.asarray(p_levels, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if p.shape != v.shape or len(p) != 11:
        raise ValueError("AUC is defined on the 11-level grid")
    if not np.allclose(np.diff(p), 0.1):
        raise ValueError("AUC requires the equally spaced 0.0..1.0 grid")
    return float(np.trapezoid(v, p))
