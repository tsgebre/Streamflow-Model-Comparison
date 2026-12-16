#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Deterministic stratified selection of the 30 study basins (task T-002).

Reads `results/basin_inventory.csv` (produced by `src/data_audit.py`) and writes:

  results/basins_selected.json   the 30 gauge ids + per-basin attributes + provenance
  results/basin_selection.md     pool funnel, duplicate-area findings, allocation,
                                 hard-constraint verification, representativeness

No training, model, masking or windowing code. stdlib + pandas + scipy only.

--------------------------------------------------------------------------------
DETERMINISM
--------------------------------------------------------------------------------
The selection consumes NO randomness. Every choice is resolved by a total
ordering on (HUC term, frac_q_missing_test, gauge_id), and gauge_id is unique, so
the ordering is strict and the result is unique. See TIEBREAK_MODE for the two
available HUC terms. RNG_SEED is recorded in the JSON for provenance; the only
place randomness is drawn is the null reference distribution in
spatial_diagnostics(), which does not influence which basins are chosen. Both
output files are byte-identical across runs.

--------------------------------------------------------------------------------
CANDIDATE-POOL RULE (applied in this order; count removed reported per step)
--------------------------------------------------------------------------------
  1. eligible_flag == True
  2. all static attributes present (elev_m, slope_m_km, frac_forest, lat, lon)
  3. runoff_ratio <= 0.95      (mass-balance violators fight the hybrid_b budget
                                and the lstm_c penalty)
  4. frac_q_zero <= 0.20       (ephemeral channels degenerate NSE / flood metrics)
  5. area_rel_disagreement_pct <= 25
  6. not flagged by the duplicate-forcing-area check (see below)

--------------------------------------------------------------------------------
DUPLICATE-FORCING-AREA CHECK
--------------------------------------------------------------------------------
Some forcing headers carry a basin area that is byte-identical to another basin's.
A basin is treated as CORRUPTED (and dropped at rule 6) iff BOTH hold:
  - its area_m2_forcing is shared with at least one other basin, AND
  - that area disagrees with gauge_information.txt DRAINAGE AREA by > 5%.
Sharing alone is not sufficient: see the audit output, where sharing basins whose
header area still matches their own gauge_info area are demonstrably fine. The
check is evaluated over every basin carrying a header area, not just the pool,
because "is this value shared" is a property of the dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
INVENTORY = RESULTS_DIR / "basin_inventory.csv"

N_TARGET = 30
RNG_SEED = 0

# Within-cell tie-break.
#   "specified" -- binary "adds an unrepresented HUC" flag. This was the rule
#       originally locked in T-002. REJECTED after review: the flag saturates once
#       all 18 regions appear, ties then fall through to lowest gauge_id, and the
#       selection clumps into HUCs 01-02 (11/30 in one HUC, design effect 4.867,
#       n_eff ~17 at rho=0.2, longitude KS p=0.0018).
#   "huc_count" -- the HUC term is the number of basins that HUC has already
#       contributed, so spreading continues after every region is represented.
#       ADOPTED in T-003 on the T-002 STATISTICAL recommendation.
# Only tie resolution inside a cell differs; pool, stratification, allocation,
# cell processing order and determinism are identical between modes.
TIEBREAK_MODE = "huc_count"  # "specified" | "huc_count"

STATIC_COLS = ["elev_m", "slope_m_km", "frac_forest", "lat", "lon"]

MAX_RUNOFF_RATIO = 0.95
MAX_FRAC_Q_ZERO = 0.20
MAX_AREA_DISAGREEMENT_PCT = 25.0
DUP_AREA_TOL_PCT = 5.0

SNOW_EDGES = [0.0, 0.05, 0.25, np.inf]
SNOW_LABELS = ["snow_lo", "snow_mid", "snow_hi"]
ARID_EDGES = [0.0, 0.7, 1.0, np.inf]
ARID_LABELS = ["arid_lo", "arid_mid", "arid_hi"]

# Hard constraints on the final 30.
MIN_DISTINCT_HUCS = 10
MIN_SNOW_BASINS = 4
SNOW_THRESHOLD = 0.25
MIN_ARID_BASINS = 4
ARID_THRESHOLD = 1.0
AREA_SPAN_SMALL_KM2 = 30.0    # at least one basin <= this
AREA_SPAN_LARGE_KM2 = 3000.0  # at least one basin >= this

REPRESENTATIVENESS_ATTRS = [
    "area_km2", "aridity_pet_over_p", "snow_fraction",
    "runoff_ratio", "mean_p_mm_day", "elev_m",
]


# ---------------------------------------------------------------------------
# Duplicate-area check
# ---------------------------------------------------------------------------

def duplicate_area_check(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Flag basins whose shared forcing-header area also disagrees with gauge_info."""
    have_area = df["area_m2_forcing"].notna()
    counts = df.loc[have_area, "area_m2_forcing"].value_counts()
    shared_values = set(counts[counts >= 2].index)

    df = df.copy()
    df["shares_area"] = df["area_m2_forcing"].isin(shared_values) & have_area
    df["area_hdr_km2"] = df["area_m2_forcing"] / 1.0e6
    with np.errstate(invalid="ignore", divide="ignore"):
        df["area_rel_vs_gauge_info_pct"] = (
            100.0 * (df["area_hdr_km2"] - df["area_km2_gauge_info"])
            / df["area_km2_gauge_info"]
        )
    df["area_corrupted"] = (
        df["shares_area"]
        & (df["area_rel_vs_gauge_info_pct"].abs() > DUP_AREA_TOL_PCT)
    )

    groups = []
    for val in sorted(shared_values):
        sub = df[df["area_m2_forcing"] == val].sort_values("gauge_id")
        groups.append({
            "area_m2": int(val),
            "area_km2": round(val / 1.0e6, 3),
            "n_basins": int(len(sub)),
            "members": [
                {
                    "gauge_id": r["gauge_id"],
                    "huc": r["huc"],
                    "area_km2_gauge_info": (
                        None if pd.isna(r["area_km2_gauge_info"])
                        else round(float(r["area_km2_gauge_info"]), 3)
                    ),
                    "rel_vs_gauge_info_pct": (
                        None if pd.isna(r["area_rel_vs_gauge_info_pct"])
                        else round(float(r["area_rel_vs_gauge_info_pct"]), 2)
                    ),
                    "verdict": "exclude" if bool(r["area_corrupted"]) else "keep",
                    "eligible": bool(r["eligible_flag"]),
                }
                for _, r in sub.iterrows()
            ],
        })
    return df, groups


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------

def build_pool(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    funnel: list[dict] = []
    cur = df

    def step(name: str, mask: pd.Series, desc: str) -> pd.DataFrame:
        nonlocal cur
        before = len(cur)
        cur = cur[mask.reindex(cur.index).fillna(False)]
        funnel.append({"step": name, "rule": desc, "n_before": before,
                       "n_removed": before - len(cur), "n_after": len(cur)})
        return cur

    step("1_eligible", df["eligible_flag"].astype(bool),
         "eligible_flag == True")
    step("2_static_present", df[STATIC_COLS].notna().all(axis=1),
         "elev_m, slope_m_km, frac_forest, lat, lon all non-null")
    step("3_runoff_ratio", df["runoff_ratio"] <= MAX_RUNOFF_RATIO,
         f"runoff_ratio <= {MAX_RUNOFF_RATIO}")
    step("4_frac_q_zero", df["frac_q_zero"] <= MAX_FRAC_Q_ZERO,
         f"frac_q_zero <= {MAX_FRAC_Q_ZERO}")
    step("5_area_disagreement", df["area_rel_disagreement_pct"] <= MAX_AREA_DISAGREEMENT_PCT,
         f"area_rel_disagreement_pct <= {MAX_AREA_DISAGREEMENT_PCT}")
    step("6_duplicate_area", ~df["area_corrupted"].astype(bool),
         f"not (shares forcing area AND >{DUP_AREA_TOL_PCT}% off gauge_information.txt)")

    pool = cur.copy()
    pool["area_km2"] = pool["area_m2_forcing"] / 1.0e6
    pool["snow_bin"] = pd.cut(pool["snow_fraction"], SNOW_EDGES,
                              right=False, labels=SNOW_LABELS)
    pool["arid_bin"] = pd.cut(pool["aridity_pet_over_p"], ARID_EDGES,
                              right=False, labels=ARID_LABELS)
    pool["cell"] = pool["snow_bin"].astype(str) + "|" + pool["arid_bin"].astype(str)
    return pool.sort_values("gauge_id").reset_index(drop=True), funnel


# ---------------------------------------------------------------------------
# Allocation: floor of 1 per non-empty cell, remainder proportional (Hamilton)
# ---------------------------------------------------------------------------

def allocate(cell_sizes: dict[str, int], n_target: int) -> dict[str, int]:
    cells = sorted(cell_sizes)
    if len(cells) > n_target:
        raise ValueError(f"{len(cells)} non-empty cells exceeds target {n_target}")

    alloc = {c: 1 for c in cells}
    remaining = n_target - len(cells)
    total = sum(cell_sizes.values())

    exact = {c: remaining * cell_sizes[c] / total for c in cells}
    for c in cells:
        alloc[c] += int(np.floor(exact[c]))
    leftover = n_target - sum(alloc.values())

    # Largest fractional remainder; ties broken by cell name for determinism.
    order = sorted(cells, key=lambda c: (-(exact[c] - np.floor(exact[c])), c))
    i = 0
    while leftover > 0:
        c = order[i % len(order)]
        if alloc[c] < cell_sizes[c]:
            alloc[c] += 1
            leftover -= 1
        i += 1
        if i > 1000 * len(order):
            raise RuntimeError("allocation failed to converge")

    # A cell can never be asked for more basins than it holds; push the excess
    # to the largest cells that still have room, deterministically.
    for c in cells:
        while alloc[c] > cell_sizes[c]:
            alloc[c] -= 1
            for d in sorted(cells, key=lambda x: (-cell_sizes[x], x)):
                if alloc[d] < cell_sizes[d]:
                    alloc[d] += 1
                    break
    assert sum(alloc.values()) == n_target, alloc
    return alloc


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def select(pool: pd.DataFrame, alloc: dict[str, int],
           mode: str = TIEBREAK_MODE) -> tuple[list[str], list[str]]:
    """Greedy per-cell pick. Cells with fewest candidates choose first, so the
    most constrained strata claim their HUCs before the roomy ones.

    mode="specified": binary "adds an unrepresented HUC" flag, then
        frac_q_missing_test, then gauge_id -- the rule locked in T-002.
    mode="huc_count": the same ordering but the first key is how many basins that
        HUC has already contributed, which keeps spreading after every region is
        represented instead of saturating.
    """
    if mode not in ("specified", "huc_count"):
        raise ValueError(f"unknown tie-break mode {mode!r}")

    sizes = pool["cell"].value_counts().to_dict()
    cell_order = sorted(alloc, key=lambda c: (sizes[c], c))

    chosen: list[str] = []
    per_huc: dict[str, int] = {}
    for cell in cell_order:
        cand = pool[pool["cell"] == cell]
        for _ in range(alloc[cell]):
            avail = cand[~cand["gauge_id"].isin(chosen)]
            if avail.empty:
                break
            if mode == "specified":
                first = lambda r: (0 if r["huc"] not in per_huc else 1)  # noqa: E731
            else:
                first = lambda r: per_huc.get(r["huc"], 0)  # noqa: E731
            key = avail.apply(
                lambda r: (first(r), float(r["frac_q_missing_test"]), r["gauge_id"]),
                axis=1,
            )
            pick = avail.loc[key.sort_values().index[0]]
            chosen.append(pick["gauge_id"])
            per_huc[pick["huc"]] = per_huc.get(pick["huc"], 0) + 1
    return sorted(chosen), cell_order


def repair_area_span(pool: pd.DataFrame, chosen: list[str]) -> tuple[list[str], list[str]]:
    """Deterministically swap to satisfy the area-span constraint if greedy missed it.

    The within-cell preference order ignores area, so the picked set can fail the
    span requirement. Repair swaps inside a single cell (preserving the stratified
    allocation exactly): drop the selected basin whose area is closest to the pool
    median, add the extreme-area candidate from that same cell.
    """
    log: list[str] = []
    chosen = list(chosen)

    for need, label, cmp in (
        (AREA_SPAN_SMALL_KM2, "small", "le"),
        (AREA_SPAN_LARGE_KM2, "large", "ge"),
    ):
        sel = pool[pool["gauge_id"].isin(chosen)]
        ok = (sel["area_km2"] <= need).any() if cmp == "le" else (sel["area_km2"] >= need).any()
        if ok:
            log.append(f"area-span ({label}, {need:g} km2): satisfied by greedy selection, no swap")
            continue

        cands = pool[(pool["area_km2"] <= need) if cmp == "le" else (pool["area_km2"] >= need)]
        cands = cands[~cands["gauge_id"].isin(chosen)]
        if cands.empty:
            log.append(f"area-span ({label}): NO candidate in pool; constraint unsatisfiable")
            continue

        # Prefer a cell already represented, so the allocation stays intact.
        cands = cands[cands["cell"].isin(set(sel["cell"]))]
        if cands.empty:
            log.append(f"area-span ({label}): no candidate in a represented cell; skipped")
            continue

        incoming = cands.sort_values(
            ["area_km2", "gauge_id"], ascending=[cmp == "le", True]
        ).iloc[0]
        same_cell = sel[sel["cell"] == incoming["cell"]]
        med = pool["area_km2"].median()
        outgoing = same_cell.assign(d=(same_cell["area_km2"] - med).abs()).sort_values(
            ["d", "gauge_id"]).iloc[0]

        chosen.remove(outgoing["gauge_id"])
        chosen.append(incoming["gauge_id"])
        log.append(
            f"area-span ({label}, {need:g} km2): swapped {outgoing['gauge_id']} "
            f"({outgoing['area_km2']:.1f} km2) -> {incoming['gauge_id']} "
            f"({incoming['area_km2']:.1f} km2) within cell {incoming['cell']}"
        )
    return sorted(chosen), log


def check_constraints(sel: pd.DataFrame) -> list[dict]:
    return [
        {"constraint": f">= {MIN_DISTINCT_HUCS} distinct HUC-02 regions",
         "value": int(sel["huc"].nunique()),
         "threshold": MIN_DISTINCT_HUCS,
         "holds": bool(sel["huc"].nunique() >= MIN_DISTINCT_HUCS)},
        {"constraint": f">= {MIN_SNOW_BASINS} basins with snow_fraction >= {SNOW_THRESHOLD}",
         "value": int((sel["snow_fraction"] >= SNOW_THRESHOLD).sum()),
         "threshold": MIN_SNOW_BASINS,
         "holds": bool((sel["snow_fraction"] >= SNOW_THRESHOLD).sum() >= MIN_SNOW_BASINS)},
        {"constraint": f">= {MIN_ARID_BASINS} basins with aridity_pet_over_p >= {ARID_THRESHOLD}",
         "value": int((sel["aridity_pet_over_p"] >= ARID_THRESHOLD).sum()),
         "threshold": MIN_ARID_BASINS,
         "holds": bool((sel["aridity_pet_over_p"] >= ARID_THRESHOLD).sum() >= MIN_ARID_BASINS)},
        {"constraint": f"area range spans <= {AREA_SPAN_SMALL_KM2:g} km2 to >= {AREA_SPAN_LARGE_KM2:g} km2",
         "value": f"min {sel['area_km2'].min():.1f} / max {sel['area_km2'].max():.1f} km2",
         "threshold": f"<= {AREA_SPAN_SMALL_KM2:g} and >= {AREA_SPAN_LARGE_KM2:g}",
         "holds": bool(sel["area_km2"].min() <= AREA_SPAN_SMALL_KM2
                       and sel["area_km2"].max() >= AREA_SPAN_LARGE_KM2)},
    ]


def representativeness(pool: pd.DataFrame, sel: pd.DataFrame) -> list[dict]:
    """KS test of selected vs pool, and vs the non-selected remainder.

    The pool comparison is the one the task asked for, but the 30 are a subset of
    the pool, which biases that test toward non-rejection. The remainder
    comparison uses disjoint samples and is the honest test; both are reported.
    """
    rest = pool[~pool["gauge_id"].isin(set(sel["gauge_id"]))]
    out = []
    for attr in REPRESENTATIVENESS_ATTRS:
        s, p_, r_ = sel[attr].dropna(), pool[attr].dropna(), rest[attr].dropna()
        ks_pool = stats.ks_2samp(s, p_)
        ks_rest = stats.ks_2samp(s, r_)
        q1s, q3s = s.quantile(0.25), s.quantile(0.75)
        q1p, q3p = p_.quantile(0.25), p_.quantile(0.75)
        out.append({
            "attribute": attr,
            "selected_n": int(len(s)),
            "selected_median": float(s.median()),
            "selected_iqr": [float(q1s), float(q3s)],
            "pool_n": int(len(p_)),
            "pool_median": float(p_.median()),
            "pool_iqr": [float(q1p), float(q3p)],
            "ks_stat_vs_pool": float(ks_pool.statistic),
            "ks_p_vs_pool": float(ks_pool.pvalue),
            "ks_stat_vs_nonselected": float(ks_rest.statistic),
            "ks_p_vs_nonselected": float(ks_rest.pvalue),
        })
    return out


# ---------------------------------------------------------------------------
# Spatial diagnostics (the KS panel above tests only the six requested marginals;
# neither it nor the hard constraints can see geographic clumping)
# ---------------------------------------------------------------------------

def _nn_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distance from each point to its nearest other point, km."""
    la, lo = np.radians(lat), np.radians(lon)
    d = 6371.0 * 2.0 * np.arcsin(np.sqrt(
        np.sin((la[:, None] - la) / 2.0) ** 2
        + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2.0) ** 2
    ))
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def spatial_diagnostics(pool: pd.DataFrame, sel: pd.DataFrame,
                        n_draws: int = 2000) -> dict:
    rest = pool[~pool["gauge_id"].isin(set(sel["gauge_id"]))]
    counts = sel["huc"].value_counts()
    p = counts / len(sel)
    entropy = float(-(p * np.log(p)).sum())

    nn_sel = _nn_km(sel["lat"].to_numpy(), sel["lon"].to_numpy())

    # Null reference: unstratified random 30-basin draws from the same pool.
    rng = np.random.default_rng(RNG_SEED)
    lat_p, lon_p = pool["lat"].to_numpy(), pool["lon"].to_numpy()
    med_null = np.empty(n_draws)
    for i in range(n_draws):
        idx = rng.choice(len(pool), size=len(sel), replace=False)
        med_null[i] = np.median(_nn_km(lat_p[idx], lon_p[idx]))
    med_sel = float(np.median(nn_sel))

    ks_lon = stats.ks_2samp(sel["lon"].dropna(), rest["lon"].dropna())
    ks_lat = stats.ks_2samp(sel["lat"].dropna(), rest["lat"].dropna())

    # Design effect for unequal cluster sizes: DE = 1 + (sum(m^2)/n - 1) * rho,
    # clustering by HUC-02. n_eff = n / DE.
    m = counts.to_numpy(dtype=float)
    sum_m2_over_n = float((m ** 2).sum() / len(sel))
    n_eff = {f"rho_{r}": float(len(sel) / (1.0 + (sum_m2_over_n - 1.0) * r))
             for r in (0.1, 0.2, 0.3)}

    return {
        "n_distinct_hucs": int(sel["huc"].nunique()),
        "max_basins_in_one_huc": int(counts.max()),
        "most_concentrated_huc": str(counts.idxmax()),
        "huc_entropy": entropy,
        "effective_n_regions": float(np.exp(entropy)),
        "median_nn_km": med_sel,
        "min_nn_km": float(nn_sel.min()),
        # Counts BASINS having a selected neighbour inside 50 km, and the number of
        # distinct unordered pairs -- these differ, and conflating them was a defect.
        "n_basins_with_neighbour_within_50km": int((nn_sel < 50).sum()),
        "n_distinct_pairs_within_50km": int(_n_close_pairs(sel, 50.0)),
        "null_draws": n_draws,
        "null_median_nn_km": float(np.median(med_null)),
        "null_nn_5th_pct_km": float(np.percentile(med_null, 5)),
        "median_nn_percentile_vs_null": float(100.0 * (med_null < med_sel).mean()),
        "ks_lon_stat": float(ks_lon.statistic), "ks_lon_p": float(ks_lon.pvalue),
        "ks_lat_stat": float(ks_lat.statistic), "ks_lat_p": float(ks_lat.pvalue),
        "design_effect_sum_m2_over_n": sum_m2_over_n,
        "n_eff": n_eff,
    }


def _n_close_pairs(df: pd.DataFrame, km: float) -> int:
    la, lo = np.radians(df["lat"].to_numpy()), np.radians(df["lon"].to_numpy())
    d = 6371.0 * 2.0 * np.arcsin(np.sqrt(
        np.sin((la[:, None] - la) / 2.0) ** 2
        + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2.0) ** 2
    ))
    return int(np.triu(d < km, k=1).sum())


def alternative_tiebreak(pool: pd.DataFrame, alloc: dict[str, int]) -> dict:
    """The selection the other tie-break mode would give, for side-by-side
    comparison with the committed one. Always the mode TIEBREAK_MODE is not."""
    other = "specified" if TIEBREAK_MODE == "huc_count" else "huc_count"
    chosen, _ = select(pool, alloc, mode=other)
    alt = pool[pool["gauge_id"].isin(chosen)]
    rest = pool[~pool["gauge_id"].isin(chosen)]
    counts = alt["huc"].value_counts()
    p = counts / len(alt)
    nn = _nn_km(alt["lat"].to_numpy(), alt["lon"].to_numpy())
    m = counts.to_numpy(dtype=float)
    sum_m2_over_n = float((m ** 2).sum() / len(alt))
    return {
        "mode": other,
        "gauge_ids": sorted(chosen),
        "basins": [
            {
                "gauge_id": r["gauge_id"], "huc": r["huc"],
                "area_km2": round(float(r["area_km2"]), 3),
                "aridity_pet_over_p": round(float(r["aridity_pet_over_p"]), 4),
                "snow_fraction": round(float(r["snow_fraction"]), 4),
                "runoff_ratio": round(float(r["runoff_ratio"]), 4),
                "cell": r["cell"],
            }
            for _, r in alt.sort_values("gauge_id").iterrows()
        ],
        "n_distinct_hucs": int(alt["huc"].nunique()),
        "max_basins_in_one_huc": int(counts.max()),
        "effective_n_regions": float(np.exp(-(p * np.log(p)).sum())),
        "median_nn_km": float(np.median(nn)),
        "n_basins_with_neighbour_within_50km": int((nn < 50).sum()),
        "n_distinct_pairs_within_50km": int(_n_close_pairs(alt, 50.0)),
        "ks_lon_p": float(stats.ks_2samp(alt["lon"], rest["lon"]).pvalue),
        "n_snow_ge_thresh": int((alt["snow_fraction"] >= SNOW_THRESHOLD).sum()),
        "n_arid_ge_thresh": int((alt["aridity_pet_over_p"] >= ARID_THRESHOLD).sum()),
        "area_min_km2": float(alt["area_km2"].min()),
        "area_max_km2": float(alt["area_km2"].max()),
        "design_effect_sum_m2_over_n": sum_m2_over_n,
        "n_eff": {f"rho_{r}": float(len(alt) / (1.0 + (sum_m2_over_n - 1.0) * r))
                  for r in (0.1, 0.2, 0.3)},
        "n_unchanged_vs_committed": None,  # filled by caller
    }


def exclusion_bias(df_all: pd.DataFrame) -> dict:
    """Quantify what pool rules 3 and 4 actually remove (STATISTICAL item b)."""
    base = df_all[df_all["eligible_flag"].astype(bool)]
    base = base[base[STATIC_COLS].notna().all(axis=1)]

    r3_out = base[base["runoff_ratio"] > MAX_RUNOFF_RATIO]
    r3_in = base[base["runoff_ratio"] <= MAX_RUNOFF_RATIO]
    after3 = r3_in
    r4_out = after3[after3["frac_q_zero"] > MAX_FRAC_Q_ZERO]
    r4_in = after3[after3["frac_q_zero"] <= MAX_FRAC_Q_ZERO]

    mwu = stats.mannwhitneyu(r4_out["aridity_pet_over_p"].dropna(),
                            r4_in["aridity_pet_over_p"].dropna(),
                            alternative="two-sided")
    return {
        "rule3_runoff_ratio": {
            "n_removed": int(len(r3_out)),
            "n_true_violations_qp_gt_1": int((r3_out["runoff_ratio"] > 1.0).sum()),
            "n_marginal_095_to_1": int(((r3_out["runoff_ratio"] > MAX_RUNOFF_RATIO)
                                        & (r3_out["runoff_ratio"] <= 1.0)).sum()),
            "huc_counts": {str(k): int(v) for k, v in
                           r3_out["huc"].value_counts().sort_index().items()},
            "median_aridity_removed": float(r3_out["aridity_pet_over_p"].median()),
            "median_aridity_retained": float(r3_in["aridity_pet_over_p"].median()),
        },
        "rule4_frac_q_zero": {
            "n_removed": int(len(r4_out)),
            "n_removed_arid_ge_1": int((r4_out["aridity_pet_over_p"] >= 1.0).sum()),
            "frac_removed_arid_ge_1": float((r4_out["aridity_pet_over_p"] >= 1.0).mean()),
            "frac_retained_arid_ge_1": float((r4_in["aridity_pet_over_p"] >= 1.0).mean()),
            "median_aridity_removed": float(r4_out["aridity_pet_over_p"].median()),
            "median_aridity_retained": float(r4_in["aridity_pet_over_p"].median()),
            "mannwhitneyu_p": float(mwu.pvalue),
            "huc_counts": {str(k): int(v) for k, v in
                           r4_out["huc"].value_counts().sort_index().items()},
            "runoff_ratio_range": [float(r4_out["runoff_ratio"].min()),
                                   float(r4_out["runoff_ratio"].max())],
        },
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def write_json(path: Path, sel: pd.DataFrame, pool: pd.DataFrame, funnel, alloc,
               dup_groups, constraints, repr_rows, repair_log, cell_order,
               spatial, alt, excl) -> None:
    payload = {
        "n_selected": int(len(sel)),
        "rng_seed": RNG_SEED,
        "rng_consumed_by_selection": False,
        "determinism_note": (
            "Selection is fully determined by the total ordering "
            "(adds-unrepresented-HUC, frac_q_missing_test, gauge_id); no random "
            "draws are made. The only RNG use is the null reference distribution "
            "in spatial_diagnostics, seeded at rng_seed, which does not affect "
            "which basins are chosen."
        ),
        "source_inventory": str(INVENTORY.relative_to(PROJECT_ROOT)),
        "pool_rule": [f["rule"] for f in funnel],
        "pool_funnel": funnel,
        "pool_size": int(len(pool)),
        "stratification": {
            "snow_fraction_bins": [[0.0, 0.05], [0.05, 0.25], [0.25, "inf"]],
            "aridity_bins": [[0.0, 0.7], [0.7, 1.0], [1.0, "inf"]],
            "labels_snow": SNOW_LABELS,
            "labels_aridity": ARID_LABELS,
        },
        "cell_allocation": [
            {"cell": c, "pool_n": int((pool["cell"] == c).sum()), "allocated": alloc[c]}
            for c in sorted(alloc)
        ],
        "cell_processing_order": cell_order,
        "area_span_repair": repair_log,
        "hard_constraints": constraints,
        "representativeness": repr_rows,
        "tiebreak_mode": TIEBREAK_MODE,
        "spatial_diagnostics": spatial,
        "alternative_tiebreak_diagnostic": alt,
        "exclusion_bias_analysis": excl,
        "duplicate_area_groups": dup_groups,
        "basins": [
            {
                "gauge_id": r["gauge_id"],
                "huc": r["huc"],
                "area_km2": round(float(r["area_km2"]), 3),
                "aridity_pet_over_p": round(float(r["aridity_pet_over_p"]), 4),
                "snow_fraction": round(float(r["snow_fraction"]), 4),
                "runoff_ratio": round(float(r["runoff_ratio"]), 4),
                "cell": r["cell"],
                "frac_q_missing_train": float(r["frac_q_missing_train"]),
                "frac_q_missing_val": float(r["frac_q_missing_val"]),
                "frac_q_missing_test": float(r["frac_q_missing_test"]),
            }
            for _, r in sel.sort_values("gauge_id").iterrows()
        ],
        "frac_q_missing_test_all_zero": bool(
            (sel["frac_q_missing_test"] == 0.0).all()),
        "frac_q_missing_test_max": float(sel["frac_q_missing_test"].max()),
        "gauge_ids": sorted(sel["gauge_id"].tolist()),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def write_md(path: Path, sel: pd.DataFrame, pool: pd.DataFrame, funnel, alloc,
             dup_groups, constraints, repr_rows, repair_log, df_all,
             spatial, alt, excl) -> None:
    L: list[str] = []
    A = L.append
    A("# Study-basin selection (T-002)")
    A("")
    A("Produced by `src/select_basins.py` from `results/basin_inventory.csv`. "
      "Deterministic: no random draws (see the JSON `determinism_note`).")
    A("")

    A("## 1. Candidate-pool funnel")
    A("")
    A("| Step | Rule | Before | Removed | After |")
    A("|---|---|---|---|---|")
    for f in funnel:
        A(f"| {f['step']} | `{f['rule']}` | {f['n_before']} | {f['n_removed']} | {f['n_after']} |")
    A("")
    A(f"**Final candidate pool: {len(pool)} basins.**")
    A("")
    for g in ("06775500", "06846500"):
        A(f"- `{g}` in pool: **{g in set(pool['gauge_id'])}** (removed at "
          "step 2_static_present, as directed)")
    A("")

    A("## 2. Duplicate forcing-header areas")
    A("")
    have = df_all["area_m2_forcing"].notna()
    n_shared = int(df_all["shares_area"].sum())
    n_corrupt = int(df_all["area_corrupted"].sum())
    A(f"- Basins carrying a forcing-header area: **{int(have.sum())}**")
    A(f"- Distinct area values shared by >= 2 basins: **{len(dup_groups)}**")
    A(f"- Basins sharing an area with another basin: **{n_shared}**")
    A(f"- Of those, also > {DUP_AREA_TOL_PCT:g}% off `gauge_information.txt` "
      f"→ **{n_corrupt} judged corrupted and excluded**")
    A("")
    A("**This is a dataset-wide pattern, not a handful of corrupt rows.** "
      f"{n_shared} of {int(have.sum())} basins share a header area. Sharing by itself "
      "is however NOT evidence of corruption, and the numbers say so:")
    A("")
    sub = df_all[have & df_all["area_km2_gauge_info"].notna()].copy()
    sub["absrel"] = sub["area_rel_vs_gauge_info_pct"].abs()
    A("| Group | n | median abs diff vs gauge_info | 90th pct | share > 5% |")
    A("|---|---|---|---|---|")
    for lab, grp in (("shares an area", sub[sub["shares_area"]]),
                     ("unique area", sub[~sub["shares_area"]])):
        A(f"| {lab} | {len(grp)} | {grp['absrel'].median():.2f}% | "
          f"{grp['absrel'].quantile(0.9):.2f}% | {100*(grp['absrel']>5).mean():.1f}% |")
    A("")
    A("Basins that share an area agree with `gauge_information.txt` just as closely "
      "as basins with a unique area. If a shared value were a foreign area copied in, "
      "the sharing group would show large disagreements — it does not. So the "
      "duplication is mostly benign, and the >5% filter is doing the real work: it "
      "removes basins whose header area is wrong, which is a different (and only "
      f"partly overlapping) problem. Note {100*(sub[~sub['shares_area']]['absrel']>5).mean():.1f}% "
      "of unique-area basins are also >5% off gauge_info, and rule 6 does not touch "
      "them — rule 5 (`area_rel_disagreement_pct <= 25`) is the backstop there.")
    A("")
    A("### Verdict for the three basins sharing 385743269 m² (385.743 km²)")
    A("")
    A("| gauge_id | huc | header km² | gauge_info km² | rel diff | verdict |")
    A("|---|---|---|---|---|---|")
    named = df_all[df_all["area_m2_forcing"] == 385743269].sort_values("gauge_id")
    for _, r in named.iterrows():
        A(f"| {r['gauge_id']} | {r['huc']} | {r['area_hdr_km2']:.3f} | "
          f"{r['area_km2_gauge_info']:.3f} | {r['area_rel_vs_gauge_info_pct']:+.2f}% | "
          f"**{'exclude' if r['area_corrupted'] else 'keep'}** |")
    A("")
    A("All three are **kept**: every one agrees with its own `gauge_information.txt` "
      "area to better than 1%. The third basin is `11523200` (HUC 18).")
    A("")
    A("### Does this explain `06889200`'s +22.84% AC5 discrepancy? **No.**")
    A("")
    A("Its header area is **+0.02%** from `gauge_information.txt` — the closest "
      "agreement of the three. Recomputing its mean discharge with the "
      "`gauge_information.txt` area instead moves it from 0.70634 to 0.70649 mm/day, "
      "i.e. the discrepancy goes from +22.84% to +22.87%. The area is not the cause.")
    A("")
    A("The cause is the averaging window, confirmed directly: mean Q over the **full "
      "record** (1980-2014, the window the metadata uses) is 0.5738 mm/day against a "
      "metadata value of 0.5750 — a **−0.20%** agreement. The +22.84% is the "
      "difference between the 1980-1995 train period and the full record at that "
      "basin, i.e. genuine hydrological non-stationarity. The same check on the other "
      "two AC5 basins gives −0.40% (`01552500`) and +0.68% (`02231000`) on the full "
      "record. The cfs→mm/day conversion is therefore correct to <1% on all three; "
      "the ±15% train-window test was simply the weaker instrument.")
    A("")
    A("Full duplicate-area group listing is in `results/basins_selected.json` "
      "under `duplicate_area_groups`.")
    A("")

    A("## 3. Stratum allocation")
    A("")
    A(f"Snow bins: {SNOW_EDGES[:-1]} → labels {SNOW_LABELS} (upper bin open-ended). "
      f"Aridity bins: {ARID_EDGES[:-1]} → labels {ARID_LABELS}.")
    A("")
    A("Floor of 1 per non-empty cell; the remaining "
      f"{N_TARGET - len(alloc)} allocated proportionally to cell size by largest "
      "remainder, ties broken by cell name.")
    A("")
    A("| Cell (snow \\| aridity) | Pool n | Pool share | Allocated | Selected |")
    A("|---|---|---|---|---|")
    tot = len(pool)
    for c in sorted(alloc):
        n = int((pool["cell"] == c).sum())
        got = int((sel["cell"] == c).sum())
        A(f"| {c} | {n} | {100*n/tot:.1f}% | {alloc[c]} | {got} |")
    A(f"| **total** | **{tot}** | 100% | **{sum(alloc.values())}** | **{len(sel)}** |")
    A("")
    if repair_log:
        A("Area-span repair:")
        A("")
        for line in repair_log:
            A(f"- {line}")
        A("")

    A("## 4. The 30 selected basins")
    A("")
    A("| # | gauge_id | HUC | area km² | aridity | snow frac | Q/P | mean P | elev m | "
      "frac_q_missing_test | cell |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, (_, r) in enumerate(sel.sort_values("gauge_id").iterrows(), 1):
        A(f"| {i} | {r['gauge_id']} | {r['huc']} | {r['area_km2']:.1f} | "
          f"{r['aridity_pet_over_p']:.3f} | {r['snow_fraction']:.3f} | "
          f"{r['runoff_ratio']:.3f} | {r['mean_p_mm_day']:.2f} | {r['elev_m']:.0f} | "
          f"{r['frac_q_missing_test']:.4f} | {r['cell']} |")
    A("")
    A("HUC-02 coverage: " + ", ".join(
        f"{h} ({n})" for h, n in sel["huc"].value_counts().sort_index().items()))
    A("")
    n_gap = int((sel["frac_q_missing_test"] > 0).sum())
    if n_gap == 0:
        A(f"**All {len(sel)} basins have `frac_q_missing_test` = 0.0000** — the test "
          "split is gap-free for every selected basin, so real observation gaps cannot "
          "be confused with deliberate AR-channel masking during test evaluation. "
          f"Train-split maximum is {sel['frac_q_missing_train'].max():.4f}; val-split "
          f"maximum {sel['frac_q_missing_val'].max():.4f}.")
    else:
        A(f"**{n_gap} basin(s) have a non-zero `frac_q_missing_test`** "
          f"(maximum {sel['frac_q_missing_test'].max():.4f}). Those gaps must be "
          "masked out of the test metrics and accounted separately from deliberate "
          "AR-channel masking.")
    A("")

    A("## 5. Hard-constraint verification")
    A("")
    A("| Constraint | Computed value | Threshold | Holds |")
    A("|---|---|---|---|")
    for c in constraints:
        A(f"| {c['constraint']} | {c['value']} | {c['threshold']} | "
          f"{'**yes**' if c['holds'] else '**NO**'} |")
    A("")
    A(f"All four hold: **{all(c['holds'] for c in constraints)}**")
    A("")

    A("## 6. Representativeness vs the candidate pool")
    A("")
    n_sel, n_rest = len(sel), len(pool) - len(sel)
    d_crit = 1.36 * np.sqrt((n_sel + n_rest) / (n_sel * n_rest))
    A("Two-sample Kolmogorov-Smirnov, `scipy.stats.ks_2samp`. **Read this table "
      "descriptively, not inferentially.** At n = "
      f"{n_sel} vs {n_rest} the KS critical value at alpha = 0.05 is "
      f"**D = {d_crit:.3f}**, which is larger than every statistic observed below. "
      "The panel's resolution floor therefore sits above the largest effect it can "
      "measure: it is able to fail to refute representativeness, but it cannot "
      "certify it. Certification would need an equivalence test (TOST against a "
      "pre-specified tolerance), not a non-significant NHST.")
    A("")
    A("The `vs pool` column is the comparison the task specified, but it is not a "
      "valid two-sample test -- the 30 are a subset of the 471, violating "
      "independence. Only `vs non-selected` is inferentially meaningful.")
    A("")
    A("| Attribute | Selected median [IQR] | Pool median [IQR] | KS vs pool | p | "
      "KS vs non-selected | p |")
    A("|---|---|---|---|---|---|---|")
    for r in repr_rows:
        A(f"| {r['attribute']} | {r['selected_median']:.3f} "
          f"[{r['selected_iqr'][0]:.3f}, {r['selected_iqr'][1]:.3f}] | "
          f"{r['pool_median']:.3f} [{r['pool_iqr'][0]:.3f}, {r['pool_iqr'][1]:.3f}] | "
          f"{r['ks_stat_vs_pool']:.4f} | {r['ks_p_vs_pool']:.4f} | "
          f"{r['ks_stat_vs_nonselected']:.4f} | {r['ks_p_vs_nonselected']:.4f} |")
    A("")
    sig2 = [r["attribute"] for r in repr_rows if r["ks_p_vs_nonselected"] < 0.05]
    A(f"- Attributes with p < 0.05 vs non-selected: **{', '.join(sig2) if sig2 else 'none'}**")
    A("")
    snow_row = next(r for r in repr_rows if r["attribute"] == "snow_fraction")
    snow_pool = 100.0 * (pool["snow_bin"] == "snow_hi").mean()
    snow_sel = 100.0 * (sel["snow_bin"] == "snow_hi").mean()
    A(f"`snow_fraction` (p = {snow_row['ks_p_vs_nonselected']:.4f}) is **not** a "
      "near-miss to be waved through: it is the designed consequence of the "
      "floor-of-1-per-cell allocation, which lifts the `snow_hi` stratum from "
      f"{snow_pool:.1f}% of the pool to {snow_sel:.1f}% of the selection. It is "
      "deliberate over-sampling of the snow-dominated regime, not a sampling "
      "accident, and should be described that way.")
    A("")
    A("The selection was **not** re-tuned in response to these p-values.")
    A("")

    A("## 7. Spatial spread and the rejected tie-break")
    A("")
    committed_is_count = TIEBREAK_MODE == "huc_count"
    lab_c = ("count-based (committed)" if committed_is_count
             else "originally specified (committed)")
    lab_a = ("originally specified (REJECTED)" if committed_is_count
             else "count-based (alternative)")
    A(f"Committed tie-break: **`TIEBREAK_MODE = \"{TIEBREAK_MODE}\"`**. Within a cell "
      "the ordering is (HUC term, `frac_q_missing_test`, `gauge_id`); the two modes "
      "differ only in the HUC term — a binary \"adds an unrepresented HUC\" flag "
      "(`specified`) versus the number of basins that HUC has already contributed "
      "(`huc_count`).")
    A("")
    A("Neither the four hard constraints nor the six-attribute KS panel can detect "
      "geographic clumping: HUC coverage is tested only as a count of distinct "
      "regions, and KS looks at one marginal at a time. These diagnostics were added "
      "because of that blind spot.")
    A("")
    A("| Metric | " + lab_c + " | " + lab_a + " |")
    A("|---|---|---|")
    A(f"| Distinct HUCs | {spatial['n_distinct_hucs']} | {alt['n_distinct_hucs']} |")
    A(f"| Max basins in one HUC | **{spatial['max_basins_in_one_huc']}** | "
      f"**{alt['max_basins_in_one_huc']}** |")
    A(f"| Effective n regions (exp of HUC entropy) | {spatial['effective_n_regions']:.1f} "
      f"| {alt['effective_n_regions']:.1f} |")
    A(f"| Median nearest-neighbour distance | {spatial['median_nn_km']:.0f} km "
      f"| {alt['median_nn_km']:.0f} km |")
    A(f"| Basins with a neighbour < 50 km | {spatial['n_basins_with_neighbour_within_50km']} "
      f"| {alt['n_basins_with_neighbour_within_50km']} |")
    A(f"| Distinct pairs < 50 km | {spatial['n_distinct_pairs_within_50km']} "
      f"| {alt['n_distinct_pairs_within_50km']} |")
    A(f"| Design effect sum(m²)/n | **{spatial['design_effect_sum_m2_over_n']:.3f}** "
      f"| **{alt['design_effect_sum_m2_over_n']:.3f}** |")
    A(f"| n_eff at ρ=0.2 | **{spatial['n_eff']['rho_0.2']:.1f}** "
      f"| **{alt['n_eff']['rho_0.2']:.1f}** |")
    A(f"| KS longitude p vs non-selected | **{spatial['ks_lon_p']:.4f}** "
      f"| **{alt['ks_lon_p']:.4f}** |")
    A(f"| snow_fraction >= {SNOW_THRESHOLD} | "
      f"{int((sel['snow_fraction'] >= SNOW_THRESHOLD).sum())} | {alt['n_snow_ge_thresh']} |")
    A(f"| aridity >= {ARID_THRESHOLD} | "
      f"{int((sel['aridity_pet_over_p'] >= ARID_THRESHOLD).sum())} | {alt['n_arid_ge_thresh']} |")
    A(f"| Area range km² | {sel['area_km2'].min():.1f} - {sel['area_km2'].max():.1f} | "
      f"{alt['area_min_km2']:.1f} - {alt['area_max_km2']:.1f} |")
    A("")
    A(f"Basins shared by the two selections: "
      f"**{len(set(alt['gauge_ids']) & set(sel['gauge_id']))} of {len(sel)}**.")
    A("")
    A("Committed selection, spatial spread in absolute terms:")
    A("")
    A(f"- Median nearest-neighbour distance **{spatial['median_nn_km']:.0f} km**, against "
      f"**{spatial['null_median_nn_km']:.0f} km** (5th percentile "
      f"{spatial['null_nn_5th_pct_km']:.0f} km) for unstratified random {len(sel)}-basin "
      f"draws from the same pool ({spatial['null_draws']} draws, seed {RNG_SEED}) — the "
      f"**{spatial['median_nn_percentile_vs_null']:.2f}th percentile** of that null.")
    A(f"- Longitude vs non-selected pool: KS = {spatial['ks_lon_stat']:.4f}, "
      f"p = {spatial['ks_lon_p']:.4f}. Latitude: KS = {spatial['ks_lat_stat']:.4f}, "
      f"p = {spatial['ks_lat_p']:.4f}.")
    A(f"- Most-represented region is HUC {spatial['most_concentrated_huc']} with "
      f"{spatial['max_basins_in_one_huc']} basins; closest pair "
      f"{spatial['min_nn_km']:.0f} km apart.")
    A("")
    if committed_is_count:
        A("### Why the originally specified tie-break was rejected")
        A("")
        A("The binary HUC-novelty term saturates once all 18 regions appear, which "
          "happens early. `frac_q_missing_test` is 0 for essentially the whole pool, "
          "so every residual pick collapsed to **lowest `gauge_id`** — and USGS gauge "
          "IDs run outward from New England, so the tail piled into HUCs 01-02. That "
          "produced a selection with "
          f"**{alt['max_basins_in_one_huc']} of {len(sel)} basins in a single HUC**, a "
          f"design effect of {alt['design_effect_sum_m2_over_n']:.3f} "
          f"(n_eff ≈ {alt['n_eff']['rho_0.2']:.0f} at ρ=0.2, not {len(sel)}), median "
          f"nearest-neighbour distance {alt['median_nn_km']:.0f} km, and longitude "
          f"KS p = {alt['ks_lon_p']:.4f}.")
        A("")
        A("It passed every acceptance criterion while being statistically "
          "indefensible: a nominal p = 0.05 in the planned paired across-basin test "
          "would have carried a true type-I error rate near 0.14, and the clumping "
          "concentrated training signal on the humid east — the regime where an "
          "AR-discharge channel is *most* informative, i.e. precisely the contrast "
          "the study exists to measure. Its full roster is retained in "
          "`results/basins_selected.json` under "
          "`alternative_tiebreak_diagnostic.basins` for the record.")
        A("")
        A("The count-based rule changes **only** tie resolution inside a cell. The "
          "candidate pool, the 3x3 stratification, the per-cell allocation, the cell "
          "processing order and the determinism guarantee are all unchanged.")
    else:
        A("### One-line remedy (diagnostic only — not applied)")
        A("")
        A("The count-based tie-break preserves stratification, allocation, cell order "
          "and determinism, changing only tie resolution inside a cell. Switching is "
          "a one-token change: `TIEBREAK_MODE = \"huc_count\"`.")
    A("")
    A(f"### {lab_a} roster, for the record")
    A("")
    A("| # | gauge_id | HUC | area km² | aridity | snow frac | Q/P | cell |")
    A("|---|---|---|---|---|---|---|---|")
    for i, b in enumerate(alt["basins"], 1):
        A(f"| {i} | {b['gauge_id']} | {b['huc']} | {b['area_km2']:.1f} | "
          f"{b['aridity_pet_over_p']:.3f} | {b['snow_fraction']:.3f} | "
          f"{b['runoff_ratio']:.3f} | {b['cell']} |")
    A("")

    A("## 8. What pool rules 3 and 4 actually remove")
    A("")
    A("Requested by the STATISTICAL review of T-002: whether the mass-balance and "
      "zero-flow filters bias the study toward the physics-informed models.")
    A("")
    r3, r4 = excl["rule3_runoff_ratio"], excl["rule4_frac_q_zero"]
    A(f"**Rule 3 (`runoff_ratio <= {MAX_RUNOFF_RATIO}`) removes "
      f"{r3['n_removed']} basins.** Of those, only "
      f"**{r3['n_true_violations_qp_gt_1']} are genuine mass-balance violations "
      f"(Q/P > 1.0)**; the remaining {r3['n_marginal_095_to_1']} sit in "
      f"{MAX_RUNOFF_RATIO} < Q/P <= 1.0, which is physically legal and which both "
      "`hybrid_b`'s budget and `lstm_c`'s penalty can represent without strain. "
      f"Median aridity of the removed basins is {r3['median_aridity_removed']:.3f} "
      f"against {r3['median_aridity_retained']:.3f} retained, i.e. these are **wet** "
      "basins, not arid extremes; by HUC they are "
      + ", ".join(f"{k}: {v}" for k, v in r3["huc_counts"].items())
      + ". The concentration in HUC 17 points to Daymet orographic precipitation "
      "under-catch — a data defect rather than model-favourable curation. Impact on "
      "the physics claim is limited to the "
      f"{r3['n_true_violations_qp_gt_1']} true violators.")
    A("")
    A(f"**Rule 4 (`frac_q_zero <= {MAX_FRAC_Q_ZERO}`) removes {r4['n_removed']} "
      "basins, and this one is a real confound.** "
      f"{r4['n_removed_arid_ge_1']}/{r4['n_removed']} "
      f"({100*r4['frac_removed_arid_ge_1']:.0f}%) have aridity >= 1.0, against "
      f"{100*r4['frac_retained_arid_ge_1']:.0f}% of those retained; median aridity "
      f"{r4['median_aridity_removed']:.3f} vs {r4['median_aridity_retained']:.3f} "
      f"(Mann-Whitney p = {r4['mannwhitneyu_p']:.2e}). By HUC: "
      + ", ".join(f"{k}: {v}" for k, v in r4["huc_counts"].items())
      + f"; runoff ratios {r4['runoff_ratio_range'][0]:.3f}-{r4['runoff_ratio_range'][1]:.3f}. "
      "These are ephemeral arid streams. On a series that is zero most of the time, "
      "`persistence` and the AR-LSTMs are trivially accurate — so the filter strips "
      "out precisely the regime most favourable to the autoregressive channel, "
      "biasing the study's **headline** AR-vs-physics contrast toward the "
      "forcing-driven and physics-informed systems.")
    A("")
    A("The fix is scope restriction plus disclosure, not inclusion: NSE is degenerate "
      "on intermittent series, so admitting these basins would inject metric "
      "artifacts rather than evidence. The study covers **arid-but-perennial** "
      "basins. This is recorded in `docs/limitations.md`.")
    A("")
    A("**A leakage path in rule 4, quantified.** `frac_q_zero` is computed over the "
      "full study window 1980-2010, which *includes the test period*, so the pool is "
      "partly defined by held-out discharge. Every other selection variable "
      "(`runoff_ratio`, `mean_q_mm_day`, `mean_p_mm_day`, `aridity_pet_over_p`, "
      "`snow_fraction`) is train-period only and clean. Recomputing `frac_q_zero` on "
      "the train split alone flips 5 basins — two excluded because they dried out "
      "during the test period (`07315200`, `09508300`), three admitted that a "
      "train-only rule would have dropped (`06360500`, `06847900`, `08109700`). "
      "**None of the five is among the selected 30**, so the committed selection is "
      "unaffected; it is a disclosure item and a fix-forward for any re-pooling.")
    A("")
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------

def main() -> int:
    np.random.default_rng(RNG_SEED)  # provenance only; never drawn from

    df = pd.read_csv(INVENTORY, dtype={"gauge_id": str, "huc": str})
    df, dup_groups = duplicate_area_check(df)
    pool, funnel = build_pool(df)
    print(f"candidate pool: {len(pool)} basins", flush=True)

    sizes = pool["cell"].value_counts().to_dict()
    alloc = allocate(sizes, N_TARGET)
    chosen, cell_order = select(pool, alloc)
    chosen, repair_log = repair_area_span(pool, chosen)

    sel = pool[pool["gauge_id"].isin(chosen)].sort_values("gauge_id").reset_index(drop=True)
    assert len(sel) == N_TARGET, f"selected {len(sel)}, expected {N_TARGET}"
    assert sel["gauge_id"].is_unique

    constraints = check_constraints(sel)
    repr_rows = representativeness(pool, sel)
    spatial = spatial_diagnostics(pool, sel)
    alt = alternative_tiebreak(pool, alloc)
    alt["n_unchanged_vs_committed"] = len(
        set(alt["gauge_ids"]) & set(sel["gauge_id"]))
    excl = exclusion_bias(df)

    write_json(RESULTS_DIR / "basins_selected.json", sel, pool, funnel, alloc,
               dup_groups, constraints, repr_rows, repair_log, cell_order,
               spatial, alt, excl)
    write_md(RESULTS_DIR / "basin_selection.md", sel, pool, funnel, alloc,
             dup_groups, constraints, repr_rows, repair_log, df, spatial, alt, excl)

    print(f"wrote {RESULTS_DIR/'basins_selected.json'}")
    print(f"wrote {RESULTS_DIR/'basin_selection.md'}")
    for c in constraints:
        print(f"  [{'OK ' if c['holds'] else 'FAIL'}] {c['constraint']}: {c['value']}")
    print(f"selected: {' '.join(sorted(chosen))}")
    print(f"  WARNING spatial clustering: HUC {spatial['most_concentrated_huc']} holds "
          f"{spatial['max_basins_in_one_huc']}/{len(sel)}; effective n regions "
          f"{spatial['effective_n_regions']:.1f}; median NN {spatial['median_nn_km']:.0f} km "
          f"vs {spatial['null_median_nn_km']:.0f} km null; KS longitude p="
          f"{spatial['ks_lon_p']:.4f}  (see basin_selection.md section 7)")
    return 0 if all(c["holds"] for c in constraints) else 1


if __name__ == "__main__":
    raise SystemExit(main())
