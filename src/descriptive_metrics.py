# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Descriptive report of pre-registered §(j) metric families that were
computed by evaluate_test.py but never aggregated or reported (Stage-B
review findings F-1, F-2, F-5; docs/phase1_completion_plan.md D-1).

Consumes results/test_metrics.json ONLY — no test-split contact (this is
already-produced evaluation output), hence no ledger row. Does not touch,
import for writing, or in any way alter results/analysis.json or
results/test_summary.md; src/analyze_results.py is imported read-only for
its basin/HUC-block machinery and shared constants so the block structure
used here cannot silently diverge from the pre-registered inferential
analysis (N_BLOCKS, N_BOOT, BOOT_SEED, load_inputs, seed_tags, unit_dicts
are the SAME functions/values analyze_results.py itself uses).

DESCRIPTIVE DISCIPLINE (A1.7): every value here is descriptive, not
inferential. No exclusion-of-zero language, no ranking of systems by CI
overlap, no BH/Holm promotion of any comparison — these are §(j) metrics
that were never part of the pre-registered inferential family (§(k): only
the primary + 5 Holm-corrected secondaries are inferential) and reporting
them now does not retroactively make them so.

Aggregation convention (matches analyze_results.py's per_basin_metric):
for each system x p in {0.0, 0.5, 1.0}, per-basin value = mean over training
seeds (endpoints: 1 shared unit per seed) and, at p = 0.5 only, additionally
over the 3 mask realizations (interior levels use the iid pattern per
amendment A19). Across-basin point estimate = median; uncertainty = 18-HUC
block-bootstrap 95% percentile CI (whole blocks resampled with replacement,
10,000 draws, seed 424242 -- A18.3's own N_BOOT/BOOT_SEED, imported not
re-declared).

Undefined-value discipline (A20.4): a metric is undefined per-replicate
when its A20 flag says so (KGE: kge_defined; peak-timing: peak_defined) or,
for POD/FAR (which carry no stored defined-flag -- only n_events, the
OBSERVED exceedance count, is stored; the predicted-event count that could
zero out FAR's denominator is not persisted per basin), when the stored
ratio itself is NaN -- the direct, on-disk signature of a zero-denominator
ratio. A basin with zero defined replicates contributes no value to the
across-basin set; a system x p cell with zero basins carrying any defined
replicate is reported as `"undefined": true` with its exact undefined-unit
count, never as a fabricated number.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_results as ar  # noqa: E402 -- reused, not reimplemented

RESULTS = ar.RESULTS
OUT_JSON = RESULTS / "descriptive_metrics.json"
OUT_MD = RESULTS / "descriptive_metrics.md"

P_LEVELS = (0.0, 0.5, 1.0)
PATTERN = "iid"  # interior pattern per amendment A19; endpoints dispatch to
                 # "shared" automatically inside ar.unit_dicts

# (output_key, value_path, flag_path). flag_path=None means "undefined iff
# the stored value itself is NaN" (used for POD/FAR, which carry no stored
# defined-flag). value_path/flag_path as a tuple means a nested lookup.
METRIC_SPECS = (
    ("kge", "kge", "kge_defined"),
    ("rmse", "rmse", None),
    ("log_nse", "log_nse", None),
    ("peak_timing_mean_abs_lag_days",
     ("peak_timing", "mean_abs_lag_days"), ("peak_timing", "peak_defined")),
    ("fhv", "fhv", None),
    ("pod95", "pod95", None),
    ("far95", "far95", None),
    ("pod99", "pod99", None),
    ("far99", "far99", None),
)

DESCRIPTIVE_BANNER = (
    "DESCRIPTIVE (design.md §(j)/§(k)): these six metric families "
    "(KGE, RMSE, log-NSE, peak-timing, FHV, POD/FAR) are pre-registered "
    "§(j) measurements that were never part of the pre-registered "
    "inferential family (the primary contrast and its 5 Holm-corrected "
    "secondaries, §(k)). No value here licenses an exclusion-of-zero "
    "reading, a ranking of systems by confidence-interval overlap, or any "
    "other inferential claim. Reported to close a §(k) reporting-completeness "
    "gap (Stage-B review findings F-1, F-2), not to add a new comparison.")


def _get(d: dict, path):
    if isinstance(path, tuple):
        for k in path:
            d = d[k]
        return d
    return d[path]


def per_basin_aggregate(units: list[dict], gauges: list[str],
                        value_path, flag_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (basin_values, n_undefined_by_basin, n_total_by_basin).

    basin_values[i] is NaN iff basin i has zero defined replicates among
    `units`. Cross-checks, when flag_path is given, that the stored flag
    agrees with the value's own NaN-ness -- a live consistency assertion
    against the A20-ruling-8 derivation in evaluate_test.py, not a re-trust
    of it.
    """
    n_basins = len(gauges)
    basin_values = np.full(n_basins, np.nan)
    n_undef = np.zeros(n_basins, dtype=np.int64)
    n_total = np.zeros(n_basins, dtype=np.int64)
    for bi, g in enumerate(gauges):
        defined_vals = []
        for u in units:
            rec = u[g]
            v = float(_get(rec, value_path))
            is_nan = math.isnan(v)
            if flag_path is not None:
                flag = bool(_get(rec, flag_path))
                if flag == is_nan:
                    raise AssertionError(
                        f"A20 flag/value mismatch at basin {g}: "
                        f"{flag_path} = {flag} but value {v!r} "
                        f"isnan={is_nan} (they must disagree: flag True "
                        "means defined means NOT nan)")
                defined = flag
            else:
                defined = not is_nan
            n_total[bi] += 1
            if defined:
                defined_vals.append(v)
            else:
                n_undef[bi] += 1
        if defined_vals:
            basin_values[bi] = float(np.mean(defined_vals))
    return basin_values, n_undef, n_total


def block_bootstrap_median_ci(basin_values: np.ndarray, huc_order: list[str],
                              blocks: dict, rng: np.random.Generator,
                              n_boot: int) -> tuple[float, float]:
    """18-HUC whole-block bootstrap, percentile 2.5/97.5, over basins that
    HAVE a defined value (NaN basins are simply absent from resampled draws
    that happen to hit them -- handled by nanmedian per draw)."""
    n_blocks = len(huc_order)
    draws = np.empty(n_boot)
    for k in range(n_boot):
        picked = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([blocks[huc_order[j]] for j in picked])
        draws[k] = np.nanmedian(basin_values[idx])
    return float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def summarize_cell(units: list[dict], gauges: list[str], value_path, flag_path,
                   huc_order: list[str], blocks: dict,
                   rng: np.random.Generator, n_boot: int) -> dict:
    basin_values, n_undef, n_total = per_basin_aggregate(
        units, gauges, value_path, flag_path)
    n_basins_with_data = int(np.sum(~np.isnan(basin_values)))
    n_undefined_units = int(n_undef.sum())
    n_total_units = int(n_total.sum())
    if n_basins_with_data == 0:
        return {
            "undefined": True, "median": None, "ci_lo": None, "ci_hi": None,
            "n_basins_with_data": 0, "n_basins_total": len(gauges),
            "n_undefined_units": n_undefined_units,
            "n_total_units": n_total_units,
        }
    median = float(np.nanmedian(basin_values))
    ci_lo, ci_hi = block_bootstrap_median_ci(basin_values, huc_order, blocks,
                                             rng, n_boot)
    return {
        "undefined": False, "median": median, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "n_basins_with_data": n_basins_with_data, "n_basins_total": len(gauges),
        "n_undefined_units": n_undefined_units, "n_total_units": n_total_units,
    }


def huc_blocks(sel: dict) -> tuple[list[str], list[str], list[str], dict]:
    """Mirrors src/analyze_results.py:main() lines 277-281 EXACTLY (same
    source object, same construction) -- not a re-derivation, a restatement
    of the same 3-line snippet against the same sel["basins"], guarded by
    ar.N_BLOCKS so a future change there is caught here, not silently
    diverged from."""
    gauges = [b["gauge_id"] for b in sel["basins"]]
    hucs = [b["huc"] for b in sel["basins"]]
    huc_order = sorted(set(hucs))
    if len(huc_order) != ar.N_BLOCKS:
        raise SystemExit(f"expected {ar.N_BLOCKS} HUC blocks, got {len(huc_order)}")
    blocks = {b: [i for i, h in enumerate(hucs) if h == b] for b in huc_order}
    return gauges, hucs, huc_order, blocks


def hybrid_b_assim_flux(tm: dict, gauges: list[str]) -> dict:
    """Per-basin absolute assimilation flux (mm), hybrid_b only, at the 3
    reporting levels -- closes F-2 (§(j) mandates the flux; only the
    dimensionless intensity was previously reported, in analysis.json)."""
    out = {}
    for p in P_LEVELS:
        units = ar.unit_dicts(tm, "hybrid_b", PATTERN, p)
        per_basin = {
            g: float(np.mean([u[g]["assim_flux"] for u in units]))
            for g in gauges
        }
        vals = np.array(list(per_basin.values()))
        out[f"{p:.1f}"] = {
            "per_basin_mm": per_basin,
            "median_mm": float(np.median(vals)),
            "min_mm": float(vals.min()),
            "max_mm": float(vals.max()),
        }
    return out


def compute() -> dict:
    tm, sel, _inv = ar.load_inputs()
    gauges, _hucs, huc_order, blocks = huc_blocks(sel)

    rng = np.random.default_rng(ar.BOOT_SEED)  # single continuing stream,
    # instantiated once and threaded through every cell in a fixed
    # (system, p, metric) order below -- this is what makes two runs of
    # compute() byte-identical (AC3): fixed seed + fixed traversal order.

    metrics_out: dict = {}
    for system in ar.ALL_SYSTEMS:
        metrics_out[system] = {}
        for p in P_LEVELS:
            units = ar.unit_dicts(tm, system, PATTERN, p)
            cell: dict = {}
            for key, value_path, flag_path in METRIC_SPECS:
                cell[key] = summarize_cell(units, gauges, value_path, flag_path,
                                           huc_order, blocks, rng, ar.N_BOOT)
            metrics_out[system][f"{p:.1f}"] = cell

    flux = hybrid_b_assim_flux(tm, gauges)

    out = {
        "meta": {
            "label": "DESCRIPTIVE",
            "banner": DESCRIPTIVE_BANNER,
            "source_git_commit": tm["meta"]["git_commit"],
            "source_config_sha256": tm["meta"]["config_sha256"],
            "n_boot": ar.N_BOOT, "boot_seed": ar.BOOT_SEED,
            "n_blocks": ar.N_BLOCKS,
            "p_levels": list(P_LEVELS), "pattern": PATTERN,
            "aggregation": (
                "per-basin = mean over training seeds (endpoints: 1 shared "
                "unit/seed) and, at p=0.5 only, additionally over the 3 "
                "mask realizations (interior pattern = iid, amendment A19); "
                "across-basin point estimate = median; CI = 18-HUC-block "
                "bootstrap percentile 95% (whole blocks resampled with "
                "replacement, 10000 draws, seed 424242, A18.3 convention, "
                "imported from src/analyze_results.py)"),
            "undefined_handling": (
                "A20.4: KGE undefined iff kge_defined=false; peak-timing "
                "undefined iff peak_defined=false; POD/FAR undefined iff "
                "the stored ratio itself is NaN (POD: zero observed-event "
                "denominator, i.e. n_events=0; FAR: zero predicted-event "
                "denominator -- not separately persisted per basin, so "
                "detected via the stored NaN, its on-disk signature). A "
                "system x p cell where ALL basins are undefined is reported "
                "as undefined=true with its exact undefined-unit count, "
                "never as a fabricated number."),
        },
        "metrics": metrics_out,
        "hybrid_b_assim_flux_mm": flux,
    }
    return out


def write_json(out: dict) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=1, sort_keys=False))


def fmt_ci(cell: dict) -> str:
    if cell["undefined"]:
        return (f"undefined (0/{cell['n_basins_total']} basins have any "
                f"defined replicate; {cell['n_undefined_units']}/"
                f"{cell['n_total_units']} unit-records undefined)")
    s = f"{cell['median']:.4f} [{cell['ci_lo']:.4f}, {cell['ci_hi']:.4f}]"
    if cell["n_undefined_units"]:
        s += (f" ({cell['n_basins_with_data']}/{cell['n_basins_total']} "
              f"basins, {cell['n_undefined_units']}/{cell['n_total_units']} "
              "unit-records excluded as undefined)")
    return s


def write_md(out: dict) -> None:
    lines = ["# Descriptive §(j) metrics not in the pre-registered inferential family",
             "",
             "**" + out["meta"]["banner"] + "**",
             "",
             f"Source: `results/test_metrics.json` "
             f"(commit `{out['meta']['source_git_commit'][:12]}`, config "
             f"`{out['meta']['source_config_sha256'][:12]}`). "
             f"Aggregation: {out['meta']['aggregation']}",
             "",
             f"Undefined-value handling: {out['meta']['undefined_handling']}",
             ""]
    metric_labels = [
        ("kge", "KGE"), ("rmse", "RMSE"), ("log_nse", "log-NSE"),
        ("peak_timing_mean_abs_lag_days", "Peak-timing mean abs lag (days)"),
        ("fhv", "FHV (%)"), ("pod95", "POD95"), ("far95", "FAR95"),
        ("pod99", "POD99"), ("far99", "FAR99"),
    ]
    for p in P_LEVELS:
        ps = f"{p:.1f}"
        lines.append(f"## p = {ps} (iid; endpoints use the shared pattern)")
        lines.append("")
        header = "| System | " + " | ".join(lbl for _, lbl in metric_labels) + " |"
        sep = "|---" * (len(metric_labels) + 1) + "|"
        lines.append(header)
        lines.append(sep)
        for system in ar.ALL_SYSTEMS:
            cell = out["metrics"][system][ps]
            row = [f"`{system}`"] + [fmt_ci(cell[key]) for key, _ in metric_labels]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines.append("## `hybrid_b` per-basin absolute assimilation flux (mm) — closes F-2")
    lines.append("")
    lines.append("Full per-basin values are in `results/descriptive_metrics.json` "
                 "under `hybrid_b_assim_flux_mm`; summary here:")
    lines.append("")
    lines.append("| p | median (mm) | min (mm) | max (mm) |")
    lines.append("|---|---|---|---|")
    for p in P_LEVELS:
        ps = f"{p:.1f}"
        f = out["hybrid_b_assim_flux_mm"][ps]
        lines.append(f"| {ps} | {f['median_mm']:.4f} | {f['min_mm']:.4f} | "
                     f"{f['max_mm']:.4f} |")
    lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n")


def verify_a20_persistence_invariant(out: dict) -> None:
    """Self-check (falsifiability, plan §4): the R1-002/A20 census found
    kge_defined=false and peak_defined=false in EXACTLY 30 records each, ALL
    and ONLY in persistence/shared/p=1.0. This function asserts that
    invariant holds in the computed descriptive-metrics output; a
    perturbation that breaks it must make this raise, not pass silently."""
    cell = out["metrics"]["persistence"]["1.0"]
    for key in ("kge", "peak_timing_mean_abs_lag_days"):
        c = cell[key]
        if not (c["undefined"] is True and c["n_basins_with_data"] == 0
                and c["n_undefined_units"] == 30 and c["n_total_units"] == 30):
            raise AssertionError(
                f"A20 persistence/p=1.0 invariant violated for {key!r}: "
                f"expected undefined=True, n_basins_with_data=0, "
                f"n_undefined_units=30/30; got {c!r}")
    # every OTHER (system, p) cell for these two metrics must have ZERO
    # undefined units (the A20 census found 0/0 everywhere else).
    for system in ar.ALL_SYSTEMS:
        for p in P_LEVELS:
            if system == "persistence" and p == 1.0:
                continue
            ps = f"{p:.1f}"
            for key in ("kge", "peak_timing_mean_abs_lag_days"):
                c = out["metrics"][system][ps][key]
                if c["n_undefined_units"] != 0:
                    raise AssertionError(
                        f"unexpected undefined units for {system}/{ps}/{key}: "
                        f"{c['n_undefined_units']} (A20 census expects 0 "
                        "everywhere except persistence/p=1.0)")
    print("[verify] A20 persistence/p=1.0 invariant holds "
          "(kge, peak-timing: exactly 30/30 undefined there, 0 everywhere else)")


def main() -> int:
    out = compute()
    verify_a20_persistence_invariant(out)
    write_json(out)
    write_md(out)
    print(f"[descriptive_metrics] wrote {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
