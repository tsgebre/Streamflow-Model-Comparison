# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Analysis stage (T-016; executes under backlog item 8).

Consumes results/test_metrics.json (written once by the ledgered evaluate_test)
plus results/basins_selected.json (HUC-02 blocks) and results/basin_inventory.csv
(frac_q_zero for the §7.4 descriptive) — and NOTHING else. No torch, no pipeline:
this stage never re-touches test data, so it is freely re-runnable; the ledger's
"once per frozen configuration" is preserved structurally.

Implements the amended §(k) with zero free choices:
  * A12: exact sign-flip test — T = unweighted mean of the 18 HUC-02 block means
    of paired per-basin ΔNSE; two-sided p = proportion of ALL 2^18 sign
    assignments (identity included) with |T| >= |T_observed|; identical
    procedure for the five secondary members (member 5 on per-basin DiD values);
    Holm over the five secondary p-values.
  * A14: adjusted Fisher-Pearson skewness g1 of the 18 block means; |g1| > 1.0
    -> the block-level sign test becomes the primary inference, sign-flip
    reported alongside labeled symmetry-sensitive.
  * A1.9: per-basin ΔNSE skewness reported with the primary.
  * A15: per-system slope/AUC on each NSE-vs-p curve; ΔNSE-on-p OLS for the
    primary pair only; every output labeled which it is.
  * A18.3: descriptive whole-curve bands — 10,000 block-resampled draws, RNG
    seed 424242, whole HUC-02 blocks with replacement, full 11-level curve
    recomputed per draw; tagged descriptive, known-imperfect coverage (A14).

Interior secondary pattern: RULED — amendment A19 (Architect, T-017) ratifies
SECONDARY_INTERIOR_PATTERN = "iid" as implemented, keeping the inferential
family within one masking family; block-masked counterparts stay descriptive.

Outputs (deterministic given inputs; no timestamps, no wall-clock):
  results/analysis.json    every computed object; top-level keys:
    meta {source_commit, config_sha, spec_echo, ruled_constants},
    per_basin_nse {system -> pattern -> p -> {gauge: value}}  (seed/mask-averaged),
    contrasts {name -> {per_basin, block_means, T, p_exact, hl, median,
                        skew_g1_blocks, skew_per_basin, sign_test_p,
                        trigger_fired, cluster_t {t, p}, wilcoxon {stat, p},
                        holm_p (secondaries)}},
    curves {system -> pattern -> {p_levels, hl, band_lo, band_hi, slope, auc}},
    primary_pair_contrast_curve {pattern -> {p_levels, delta_hl, ols_slope}},
    variance_decomposition, physical, intermittency
  results/test_summary.md  tables with an INFERENTIAL / DESCRIPTIVE banner on
    every section; the §(k) scope-limit sentence attached to the primary; no
    interval characterized as excluding zero.
"""

from __future__ import annotations

import json
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
METRICS_JSON = RESULTS / "test_metrics.json"
SELECTED_JSON = RESULTS / "basins_selected.json"
INVENTORY_CSV = RESULTS / "basin_inventory.csv"
OUT_JSON = RESULTS / "analysis.json"
OUT_MD = RESULTS / "test_summary.md"

N_BLOCKS = 18
N_FLIPS = 2 ** N_BLOCKS                  # 262,144 — full enumeration (A12)
SKEW_TRIGGER = 1.0                       # A14: |g1| > 1.0 on the block means
N_BOOT = 10_000                          # A18.3
BOOT_SEED = 424242                       # A18.3
SECONDARY_INTERIOR_PATTERN = "iid"       # ruled: amendment A19 (T-017)
P_LEVELS = [round(0.1 * i, 1) for i in range(11)]
TRAINABLE = ("lstm_f", "lstm_a", "lstm_a2", "lstm_c", "hybrid_b")
ALL_SYSTEMS = TRAINABLE + ("climatology", "persistence")

DESCRIPTIVE_BAND_TAG = ("descriptive, known-imperfect coverage at 18 blocks "
                        "(A14); licenses no exclusion-of-zero reading")
PRIMARY_SCOPE_LIMIT = (
    "Scope limit (§k): at p = 1.0 the assimilation increment is identically "
    "zero, so this contrast compares two forcing-only predictors and makes no "
    "inferential claim about the assimilation mechanism; assimilation is "
    "addressed only by secondary members 1, 4 and 5.")


# --------------------------------------------------------------------------- #
# Pure statistics (unit-tested in tests/test_analysis.py)
# --------------------------------------------------------------------------- #


def hodges_lehmann(x: np.ndarray) -> float:
    """Median of all Walsh averages (x_i + x_j)/2, i <= j."""
    x = np.asarray(x, dtype=np.float64)
    walsh = [(x[i] + x[j]) / 2.0 for i, j in
             combinations_with_replacement(range(len(x)), 2)]
    return float(np.median(walsh))


def adjusted_skewness(x: np.ndarray) -> float:
    """Adjusted Fisher-Pearson g1 (the A14 statistic)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    m = x.mean()
    m2 = ((x - m) ** 2).mean()
    m3 = ((x - m) ** 3).mean()
    if m2 == 0:
        return 0.0
    g1 = m3 / m2 ** 1.5
    return float(g1 * np.sqrt(n * (n - 1)) / (n - 2))


def sign_flip_p(block_means: np.ndarray) -> tuple[float, float]:
    """A12: T = mean of block means; exact two-sided p over ALL sign
    assignments (identity included), |T'| >= |T_obs|.

    Amendment A21 (single-path statistic). The identity and full-flip sign
    assignments are guaranteed to tie in |T| — flipping every block negates
    T exactly, and IEEE negation is exact — so the exact test's minimum
    attainable two-sided p is structurally 2/2^n. The pre-A21 code computed
    T_obs via `bm.mean()` (a pairwise numpy reduction) but the enumerated
    T values via `signs @ bm / n` (a BLAS matrix-vector product): two
    different floating-point summation paths that can disagree by ~1 ulp,
    which occasionally broke the guaranteed tie and let the reported p fall
    below the test's own floor. T_obs is now read off the SAME enumeration
    array at the identity row rather than recomputed independently.

    Implementation note (found while implementing this amendment, reported
    alongside it): reading T_obs off the identity row of `signs @ bm` alone
    is NOT sufficient — verified directly that BLAS's matrix-vector product
    does not, in practice, apply an identical per-row summation order (167764
    of 262144 rows at n=18 disagreed with a row-independent reference by up
    to ~1.4e-16), so the identity/full-flip rows of `signs @ bm` can still
    fail to tie exactly. `(signs * bm).sum(axis=1)` does NOT go through BLAS:
    numpy's per-row reduction is a fixed, data-independent, size-only
    algorithm, so every row of a fixed length n is summed via the identical
    tree regardless of row content — negating every term (exact under IEEE)
    then following that identical tree gives an exact sign flip of the
    result. This is what actually delivers the guarantee this docstring (and
    A21) describes; `signs @ bm` does not.
    """
    bm = np.asarray(block_means, dtype=np.float64)
    n = len(bm)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    identity_row = 2 ** n - 1
    assert (signs[identity_row] == 1).all(), "bit encoding assumption violated"
    t_all = (signs * bm).sum(axis=1) / n
    t_obs = t_all[identity_row]
    p = float((np.abs(t_all) >= abs(t_obs)).mean())
    assert p >= 2 / 2 ** n, (
        f"A21 floor violated: p={p!r} < 2/2^{n} — the identity/full-flip tie "
        "did not hold; this must never happen by construction")
    return float(t_obs), p


def block_sign_test_p(block_means: np.ndarray) -> float:
    """A14 fallback: exact two-sided binomial sign test on the block means
    (zeros dropped, as is standard)."""
    bm = np.asarray(block_means, dtype=np.float64)
    nz = bm[bm != 0]
    k = int((nz > 0).sum())
    return float(stats.binomtest(k, len(nz), 0.5).pvalue) if len(nz) else 1.0


def cluster_t(block_means: np.ndarray) -> dict:
    bm = np.asarray(block_means, dtype=np.float64)
    t = bm.mean() / (bm.std(ddof=1) / np.sqrt(len(bm)))
    p = 2.0 * stats.t.sf(abs(t), df=len(bm) - 1)
    return {"t": float(t), "p": float(p), "df": len(bm) - 1}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def variance_components(values_3x3: np.ndarray) -> dict:
    """Seed vs mask-realization components from a (3 seeds, 3 masks) table:
    variance of seed means (ddof=1), variance of mask means, total variance."""
    v = np.asarray(values_3x3, dtype=np.float64)
    if v.shape != (3, 3):
        raise ValueError("variance decomposition needs the 3x3 seed x mask table")
    return {"seed_var": float(v.mean(axis=1).var(ddof=1)),
            "mask_var": float(v.mean(axis=0).var(ddof=1)),
            "total_var": float(v.var(ddof=1))}


# --------------------------------------------------------------------------- #
# Loading and aggregation
# --------------------------------------------------------------------------- #


def load_inputs() -> tuple[dict, dict, pd.DataFrame]:
    for p in (METRICS_JSON, SELECTED_JSON, INVENTORY_CSV):
        if not p.exists():
            raise SystemExit(f"missing input {p}")
    tm = json.loads(METRICS_JSON.read_text())
    if "meta" not in tm or "metrics" not in tm:
        raise SystemExit("test_metrics.json: missing meta/metrics keys")
    for s in ALL_SYSTEMS:
        if s not in tm["metrics"]:
            raise SystemExit(f"test_metrics.json: system {s!r} absent")
    sel = json.loads(SELECTED_JSON.read_text())
    inv = pd.read_csv(INVENTORY_CSV, dtype={"gauge_id": str})
    return tm, sel, inv


def seed_tags(system: str) -> list[str]:
    return ["det"] if system in ("climatology", "persistence") else ["0", "1", "2"]


def unit_dicts(tm: dict, system: str, pattern: str, p: float) -> list[dict]:
    """All (seed, mask-seed) per-basin metric dicts for a condition; endpoints
    live under pattern 'shared' with mask tag 'det'."""
    key_pat = "shared" if p in (0.0, 1.0) else pattern
    out = []
    for st in seed_tags(system):
        node = tm["metrics"][system][st][key_pat][f"{p:.1f}"]
        for ms_tag, unit in node.items():
            out.append(unit)
    return out


def per_basin_metric(tm: dict, system: str, pattern: str, p: float,
                     metric: str, gauges: list[str]) -> np.ndarray:
    """Seed- and mask-averaged per-basin values (A12 aggregation): 3-seed means
    at the endpoints, 3-seed x 3-mask means interior."""
    units = unit_dicts(tm, system, pattern, p)
    vals = np.array([[u[g][metric] for g in gauges] for u in units],
                    dtype=np.float64)
    return vals.mean(axis=0)


# --------------------------------------------------------------------------- #
# Contrast machinery
# --------------------------------------------------------------------------- #


def block_means_of(delta: np.ndarray, hucs: list[str]) -> np.ndarray:
    order = sorted(set(hucs))
    if len(order) != N_BLOCKS:
        raise SystemExit(f"expected {N_BLOCKS} HUC blocks, got {len(order)}")
    return np.array([delta[[h == b for h in hucs]].mean() for b in order])


def contrast(delta: np.ndarray, gauges: list[str], hucs: list[str]) -> dict:
    bm = block_means_of(delta, hucs)
    t_obs, p_exact = sign_flip_p(bm)
    g1 = adjusted_skewness(bm)
    trigger = abs(g1) > SKEW_TRIGGER
    wil = stats.wilcoxon(delta)
    return {
        "per_basin": dict(zip(gauges, delta.tolist())),
        "block_means": bm.tolist(),
        "T": t_obs, "p_exact": p_exact,
        "hl": hodges_lehmann(delta),
        "median": float(np.median(delta)),
        "skew_g1_blocks": g1,
        "skew_per_basin": adjusted_skewness(delta),      # A1.9
        "trigger_fired": bool(trigger),
        "sign_test_p": block_sign_test_p(bm),            # primary iff triggered
        "cluster_t": cluster_t(bm),
        "wilcoxon": {"stat": float(wil.statistic), "p": float(wil.pvalue),
                     "caveat": "design effect 1.867, n_eff ~= 25.6 at rho=0.2"},
    }


# --------------------------------------------------------------------------- #
# Main analysis
# --------------------------------------------------------------------------- #


def main() -> int:
    tm, sel, inv = load_inputs()
    gauges = [b["gauge_id"] for b in sel["basins"]]
    hucs = [b["huc"] for b in sel["basins"]]
    huc_order = sorted(set(hucs))
    blocks = {b: [i for i, h in enumerate(hucs) if h == b] for b in huc_order}

    def nse_vec(system, pattern, p):
        return per_basin_metric(tm, system, pattern, p, "nse", gauges)

    # ---- contrasts (INFERENTIAL) -------------------------------------------
    d_primary = nse_vec("hybrid_b", "iid", 1.0) - nse_vec("lstm_a2", "iid", 1.0)
    sp = SECONDARY_INTERIOR_PATTERN
    d_1 = nse_vec("hybrid_b", sp, 0.5) - nse_vec("lstm_a2", sp, 0.5)
    d_2 = nse_vec("lstm_c", "iid", 1.0) - nse_vec("lstm_a2", "iid", 1.0)
    d_3 = nse_vec("hybrid_b", "iid", 1.0) - nse_vec("lstm_a", "iid", 1.0)
    d_4 = nse_vec("hybrid_b", "iid", 0.0) - nse_vec("lstm_a2", "iid", 0.0)
    d_5 = d_1 - d_primary                                  # per-basin DiD (A12)

    contrasts = {"primary": contrast(d_primary, gauges, hucs)}
    contrasts["primary"]["scope_limit"] = PRIMARY_SCOPE_LIMIT
    sec_names = ["secondary_1_p05", "secondary_2_penalties",
                 "secondary_3_vs_lstm_a", "secondary_4_p0_cost",
                 "secondary_5_did"]
    for name, d in zip(sec_names, (d_1, d_2, d_3, d_4, d_5)):
        contrasts[name] = contrast(d, gauges, hucs)
    holm_adj = holm([contrasts[n]["p_exact"] for n in sec_names])
    for name, hp in zip(sec_names, holm_adj):
        contrasts[name]["holm_p"] = hp

    # ---- descriptive curves with A18.3 bands -------------------------------
    rng = np.random.default_rng(BOOT_SEED)
    curves: dict = {}
    for system in ALL_SYSTEMS:
        curves[system] = {}
        for pattern in ("iid", "block"):
            per_level = [nse_vec(system, pattern, p) for p in P_LEVELS]
            hl_curve = [hodges_lehmann(v) for v in per_level]
            lo_band, hi_band = [], []
            draws = np.empty((N_BOOT, len(P_LEVELS)))
            for k in range(N_BOOT):
                picked = rng.integers(0, N_BLOCKS, N_BLOCKS)
                idx = np.concatenate([blocks[huc_order[j]] for j in picked])
                for li, v in enumerate(per_level):
                    draws[k, li] = hodges_lehmann(v[idx])
            lo_band = np.percentile(draws, 2.5, axis=0).tolist()
            hi_band = np.percentile(draws, 97.5, axis=0).tolist()
            hl_arr = np.array(hl_curve)
            p_arr = np.array(P_LEVELS)
            pc = p_arr - p_arr.mean()
            curves[system][pattern] = {
                "p_levels": P_LEVELS, "hl": hl_curve,
                "band_lo": lo_band, "band_hi": hi_band,
                "band_tag": DESCRIPTIVE_BAND_TAG,
                "slope_per_system": float(
                    (pc * (hl_arr - hl_arr.mean())).sum() / (pc ** 2).sum()),
                "auc_per_system": float(np.trapezoid(hl_arr, p_arr)),
            }

    primary_pair_curve = {}
    for pattern in ("iid", "block"):
        deltas = [hodges_lehmann(nse_vec("hybrid_b", pattern, p)
                                 - nse_vec("lstm_a2", pattern, p))
                  for p in P_LEVELS]
        d_arr = np.array(deltas)
        p_arr = np.array(P_LEVELS)
        pc = p_arr - p_arr.mean()
        primary_pair_curve[pattern] = {
            "p_levels": P_LEVELS, "delta_hl": deltas,
            "ols_slope_delta_on_p": float(
                (pc * (d_arr - d_arr.mean())).sum() / (pc ** 2).sum()),
            "label": "A15: contrast-curve OLS, primary pair only",
        }

    # ---- variance decomposition (DESCRIPTIVE) ------------------------------
    var_dec: dict = {}
    for system in TRAINABLE:
        rows = []
        for pattern in ("iid", "block"):
            for p in P_LEVELS[1:-1]:
                node = tm["metrics"][system]
                comp_by_basin = []
                for g in gauges:
                    tab = np.array(
                        [[node[st][pattern][f"{p:.1f}"][ms][g]["nse"]
                          for ms in ("1000", "1001", "1002")]
                         for st in ("0", "1", "2")])
                    comp_by_basin.append(variance_components(tab))
                rows.append({
                    "pattern": pattern, "p": p,
                    "seed_var_median": float(np.median(
                        [c["seed_var"] for c in comp_by_basin])),
                    "mask_var_median": float(np.median(
                        [c["mask_var"] for c in comp_by_basin])),
                    "total_var_median": float(np.median(
                        [c["total_var"] for c in comp_by_basin])),
                })
        var_dec[system] = rows

    # ---- physical consistency (DESCRIPTIVE) --------------------------------
    physical: dict = {}
    for system in ALL_SYSTEMS:
        by_level = {}
        for p in (0.0, 0.5, 1.0):
            units = unit_dicts(tm, system, "iid", p)
            cum = np.array([[u[g]["cum_ratio"] for g in gauges] for u in units]
                           ).mean(axis=0)
            neg = int(sum(u[g]["neg_count"] for u in units for g in gauges))
            rec_rate = [np.nanmean([u[g]["recession"]["rate"] for u in units])
                        for g in gauges]
            rec_n = [int(np.mean([u[g]["recession"]["n_qualifying"]
                                  for u in units])) for g in gauges]
            entry = {"cum_ratio_median": float(np.median(cum)),
                     "neg_count_total": neg,
                     "recession_rate_by_basin": dict(zip(gauges, rec_rate)),
                     "recession_denominator_by_basin": dict(zip(gauges, rec_n))}
            if system == "hybrid_b":
                entry["mass_resid_max"] = float(max(
                    u[g]["mass_resid_max"] for u in units for g in gauges))
                entry["neg_storage_total"] = int(sum(
                    u[g]["neg_storage_count"] for u in units for g in gauges))
                entry["assim_intensity_median"] = float(np.median(
                    np.array([[u[g]["assim_intensity"] for g in gauges]
                              for u in units]).mean(axis=0)))
            by_level[f"{p:.1f}"] = entry
        physical[system] = by_level

    # ---- §7.4 intermittency (DESCRIPTIVE, direction-neutral) ---------------
    fq = dict(zip(inv["gauge_id"], inv["frac_q_zero"]))
    sel_band = [(g, float(fq[g])) for g in gauges if 0.05 < float(fq[g]) <= 0.20]
    gap = dict(zip(gauges, d_primary.tolist()))
    inter = {
        "band_definition": "roster basins with frac_q_zero in (0.05, 0.20]",
        "leakage_caveat": "frac_q_zero spans the test period (limitations 1c)",
        "n_in_band": len(sel_band),
        "points": [{"gauge_id": g, "frac_q_zero": v, "primary_gap_nse": gap[g]}
                   for g, v in sel_band],
        "spearman_rho": (float(stats.spearmanr(
            [v for _, v in sel_band],
            [gap[g] for g, _ in sel_band]).statistic)
            if len(sel_band) >= 3 else None),
        "status": "descriptive under §(k); no inferential claim",
    }

    # ---- write -------------------------------------------------------------
    analysis = {
        "meta": {
            "source_commit": tm["meta"]["git_commit"],
            "source_config_sha256": tm["meta"]["config_sha256"],
            "ruled_constants": {
                "n_flips": N_FLIPS, "skew_trigger": SKEW_TRIGGER,
                "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                "secondary_interior_pattern": SECONDARY_INTERIOR_PATTERN,
                "holm_family_size": len(sec_names)},
        },
        "contrasts": contrasts,
        "curves": curves,
        "primary_pair_contrast_curve": primary_pair_curve,
        "variance_decomposition": var_dec,
        "physical": physical,
        "intermittency": inter,
    }
    OUT_JSON.write_text(json.dumps(analysis, indent=1))
    write_summary(analysis)
    print(f"[analyze] wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


def write_summary(a: dict) -> None:
    c = a["contrasts"]
    pr = c["primary"]
    L: list[str] = []
    A = L.append
    A("# Test-split results summary (analysis stage)")
    A("")
    A("Generated by `analyze_results.py` from `results/test_metrics.json` "
      "(evaluation performed once under the §(l) ledger; this stage never "
      "re-touches test data and is freely re-runnable).")
    A("")
    A("## PRIMARY CONTRAST — INFERENTIAL (pre-registered, reported "
      "unconditionally)")
    A("")
    inference = ("block-level sign test (A14 trigger FIRED; sign-flip reported "
                 "alongside, symmetry-sensitive)" if pr["trigger_fired"]
                 else "exact block sign-flip permutation (A12)")
    A(f"`hybrid_b` − `lstm_a2` at iid p = 1.0. Operative inference: {inference}.")
    A("")
    A("| Quantity | Value |")
    A("|---|---|")
    A(f"| Hodges–Lehmann ΔNSE | {pr['hl']:.6f} |")
    A(f"| Across-basin median (descriptive companion) | {pr['median']:.6f} |")
    A(f"| T (mean of 18 block means) | {pr['T']:.6f} |")
    A(f"| Exact two-sided p (2^18 enumeration) | {pr['p_exact']:.6g} |")
    A(f"| Block-mean skewness g1 (A14 trigger at |g1| > 1.0) | "
      f"{pr['skew_g1_blocks']:.4f} — trigger "
      f"{'FIRED' if pr['trigger_fired'] else 'not fired'} |")
    A(f"| Block-level sign test p | {pr['sign_test_p']:.6g} |")
    A(f"| Cluster-t (17 df) | t = {pr['cluster_t']['t']:.4f}, "
      f"p = {pr['cluster_t']['p']:.6g} |")
    A(f"| Wilcoxon (support; {pr['wilcoxon']['caveat']}) | "
      f"p = {pr['wilcoxon']['p']:.6g} |")
    A(f"| Per-basin ΔNSE skewness (A1.9) | {pr['skew_per_basin']:.4f} |")
    A("")
    A(pr["scope_limit"])
    A("")
    A("## SECONDARY FAMILY — INFERENTIAL (Holm-corrected within the family)")
    A("")
    A("| Member | HL ΔNSE | exact p | Holm p |")
    A("|---|---|---|---|")
    for name in ("secondary_1_p05", "secondary_2_penalties",
                 "secondary_3_vs_lstm_a", "secondary_4_p0_cost",
                 "secondary_5_did"):
        s = c[name]
        A(f"| {name} | {s['hl']:.6f} | {s['p_exact']:.6g} | {s['holm_p']:.6g} |")
    A("")
    A("If any member is significant while the primary is not, that is a failure "
      "of the pre-registered claim with an exploratory observation attached — "
      "never support (§k ruling).")
    A("")
    A("## DEGRADATION CURVES — DESCRIPTIVE")
    A("")
    A(f"Whole-curve block-resampled bands ({N_BOOT} draws, seed {BOOT_SEED}, "
      f"A18.3): {DESCRIPTIVE_BAND_TAG}. Intervals are reported as ranges only; "
      "none is characterized as excluding or including zero.")
    A("")
    A("| System | Pattern | slope (per-system, A15) | AUC (per-system, A15) |")
    A("|---|---|---|---|")
    for system, pats in a["curves"].items():
        for pattern, cv in pats.items():
            A(f"| `{system}` | {pattern} | {cv['slope_per_system']:.4f} | "
              f"{cv['auc_per_system']:.4f} |")
    A("")
    for pattern, cv in a["primary_pair_contrast_curve"].items():
        A(f"Primary-pair contrast-curve OLS (ΔNSE on p, {pattern}, A15): "
          f"{cv['ols_slope_delta_on_p']:.4f}.")
    A("")
    A("## VARIANCE DECOMPOSITION — DESCRIPTIVE")
    A("")
    A("Median across basins of per-basin seed/mask variance components "
      "(interior levels; A1.10). Full tables in analysis.json.")
    A("")
    A("## PHYSICAL CONSISTENCY — DESCRIPTIVE")
    A("")
    A("Recession rates are stored WITH their per-basin qualifying-day "
      "denominators (§j); hybrid_b mass residual, storage non-negativity, and "
      "assimilation intensity per level in analysis.json.")
    A("")
    A("## INTERMITTENCY (§7.4) — DESCRIPTIVE, direction-neutral")
    A("")
    i = a["intermittency"]
    A(f"{i['n_in_band']} roster basins in the frac_q_zero (0.05, 0.20] band; "
      f"Spearman rho = {i['spearman_rho']}; {i['leakage_caveat']}; "
      f"{i['status']}.")
    A("")
    OUT_MD.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
