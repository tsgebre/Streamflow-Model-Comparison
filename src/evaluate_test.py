# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Ledgered test-split evaluation (T-015; executes under backlog item 7).

THE ONLY MODULE THAT MAY REQUEST TEST WINDOWS. Everything else goes through
train.safe_extract, which refuses the test split structurally. Design §(l) gate,
enforced IN ORDER by `run_gated` before any model or test-data access:

  1. --confirm-final flag, else refuse;
  2. `git status --porcelain` empty (tree clean; HEAD recorded as the frozen
     configuration), else refuse;
  3. config SHA-256 over the resolved evaluation spec;
  4. ledger row appended to results/run_ledger.md — BEFORE any metric is
     written or any test window is read, so an aborted run still leaves a trace.
     Rows are append-only; existing ledger prose is never modified.

Evaluation (pre-registered grid): 7 systems — 5 trainable × 3 training seeds
(best.pt checkpoints selected by the A17 criterion; lstm_c at the A16-selected λ
pair parsed from results/training_summary.md) + climatology and persistence
(deterministic, seed key "det") — over 20 masking conditions (11 levels × 2
patterns with shared endpoints), mask-realization seeds 1000-1002 for
0 < p < 1 (single deterministic realization at the endpoints; seeds disjoint
from training seeds per §e). Series per A18: daily, position-269 (final
supervised position) of the window ending at each day; 3,383 days per basin.

Output: results/test_metrics.json ONLY — raw per-basin metrics; no summary
prose, no analysis, no figures (the A12/Holm/HL inference and all descriptive
tables happen in a later stage that consumes this JSON and never re-touches
test data). Schema:

  {
    "meta": {git_commit, config_sha256, ledger_rows: [ints], spec: {...}},
    "metrics": {system: {seed("0"|"1"|"2"|"det"):
        {pattern("iid"|"block"|"shared"): {p("0.0".."1.0"):
            {mask_seed("1000"|"1001"|"1002"|"det"):
                {gauge_id: {metric: value, ...}}}}}}}
  }

RESUMABLE: completed (system, seed, pattern, p, mask_seed) units are stored
under runs/test_eval/units/ (gitignored) and skipped on re-invocation; a
resumed invocation appends ITS OWN ledger row whose reason references the first
row (contract: every invocation leaves a row). Prints per-unit timing after the
first unit and a total wall-clock projection to stdout (never into results/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

import metrics
import train
from data import pipeline
from data.config import (
    MASK_LEVELS, MASK_SEEDS, PROJECT_ROOT, RESULTS_DIR, SEQ_LEN,
)
from data.masking import make_mask
from models import climatology, persistence

LEDGER = RESULTS_DIR / "run_ledger.md"
OUT_JSON = RESULTS_DIR / "test_metrics.json"
SUMMARY_MD = RESULTS_DIR / "training_summary.md"
EVAL_DIR = train.RUNS_DIR / "test_eval"
UNITS_DIR = EVAL_DIR / "units"
META_JSON = EVAL_DIR / "meta.json"

FINAL_POS = SEQ_LEN - 1          # A18: index 269, the final supervised position
TRAINABLE = ("lstm_f", "lstm_a", "lstm_a2", "lstm_c", "hybrid_b")
DETERMINISTIC = ("climatology", "persistence")
SEEDS = (0, 1, 2)
BATCH = 256


# --------------------------------------------------------------------------- #
# Gate (pure pieces are unit-tested; run_gated pins the ordering structurally)
# --------------------------------------------------------------------------- #


def assert_clean_tree(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit(
            "REFUSING: working tree is dirty relative to HEAD; §(l) requires "
            "the frozen configuration. Commit or stash first.\n" + porcelain)


def git_head() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"REFUSING: cannot resolve git HEAD: {out.stderr}")
    return out.stdout.strip()


def git_porcelain() -> str:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"REFUSING: git status failed: {out.stderr}")
    return out.stdout


def format_ledger_row(n: int, utc_ts: str, commit: str, cfg_sha: str,
                      model_set: str, levels: str, reason: str) -> str:
    return (f"| {n} | {utc_ts} | {commit[:12]} | {cfg_sha[:12]} | "
            f"{model_set} | {levels} | {reason} |")


def count_ledger_rows(text: str) -> int:
    """Data rows are lines matching '| <int> |' — the header row is '| # |'."""
    return len(re.findall(r"^\|\s*\d+\s*\|", text, flags=re.M))


def append_ledger_row(commit: str, cfg_sha: str, model_set: str, levels: str,
                      reason: str) -> int:
    """Append-only: the new row goes immediately after the last table line;
    no existing line is modified or deleted."""
    text = LEDGER.read_text()
    n = count_ledger_rows(text) + 1
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = format_ledger_row(n, ts, commit, cfg_sha, model_set, levels, reason)
    lines = text.splitlines()
    # insert after the last table row (or after the header separator if none)
    idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\|\s*\d+\s*\|", line) or line.startswith("|---"):
            idx = i
    if idx is None:
        raise SystemExit("REFUSING: ledger table not found in run_ledger.md")
    lines.insert(idx + 1, row)
    LEDGER.write_text("\n".join(lines) + "\n")
    print(f"[eval] ledger row {n} appended BEFORE any test-data access", flush=True)
    return n


def run_gated(confirm_final: bool, git_head_fn, git_porcelain_fn,
              ledger_append_fn, evaluate_fn):
    """The §(l) ordering, structural: flag -> clean tree -> ledger row -> data.
    evaluate_fn is not called (and cannot be) before the ledger row exists."""
    if not confirm_final:
        raise SystemExit(
            "REFUSING: test-split evaluation requires --confirm-final "
            "(design.md §l). This is the once-per-frozen-configuration gate.")
    commit = git_head_fn()
    assert_clean_tree(git_porcelain_fn())
    row_n = ledger_append_fn(commit)
    return evaluate_fn(commit, row_n)


# --------------------------------------------------------------------------- #
# Evaluation spec
# --------------------------------------------------------------------------- #


def conditions() -> list[tuple[str, float, int | None]]:
    """The 20 distinct masking conditions × mask seeds: ('shared', 0.0, None),
    ('shared', 1.0, None), and 9 interior levels × 2 patterns × 3 seeds = 56
    evaluation units per model instance."""
    out: list[tuple[str, float, int | None]] = [
        ("shared", 0.0, None), ("shared", 1.0, None)]
    for pattern in ("iid", "block"):
        for p in MASK_LEVELS:
            if p in (0.0, 1.0):
                continue
            for ms in MASK_SEEDS:
                out.append((pattern, float(p), int(ms)))
    return out


def parse_lstm_c_lambdas(summary_text: str) -> tuple[float, float]:
    """The A16-selected pair, from results/training_summary.md. All lstm_c rows
    must agree (they are seeds 0-2 at the single winner); anything else refuses."""
    pairs = set()
    for m in re.finditer(
            r"^\|\s*`lstm_c`\s*\|\s*\d+\s*\|\s*([0-9.eE+-]+)\s*\|"
            r"\s*([0-9.eE+-]+)\s*\|", summary_text, flags=re.M):
        pairs.add((float(m.group(1)), float(m.group(2))))
    if len(pairs) != 1:
        raise SystemExit(
            f"REFUSING: expected exactly one lstm_c λ pair in "
            f"{SUMMARY_MD}, found {sorted(pairs)}")
    return pairs.pop()


def build_spec(lam: tuple[float, float]) -> dict:
    return {
        "series": "A18 daily, window position 269 (one-day-ahead), "
                  "3383 days/basin",
        "systems": list(TRAINABLE) + list(DETERMINISTIC),
        "training_seeds": list(SEEDS),
        "mask_seeds": list(MASK_SEEDS),
        "mask_levels": list(MASK_LEVELS),
        "patterns": ["iid", "block"],
        "lstm_c_lambda": {"mb": lam[0], "rec": lam[1]},
        "log_nse_eps": metrics.LOG_EPS,
        "checkpoint_criterion": "A17 best validation NSE at p=0",
    }


def config_sha256(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Per-unit evaluation
# --------------------------------------------------------------------------- #


def condition_mask(pattern: str, p: float, ms: int | None, n_windows: int):
    if p == 0.0:
        return None
    if p == 1.0:
        return np.ones((n_windows, SEQ_LEN), dtype=bool)
    return make_mask(pattern, n_windows, p, seed=ms, seq_len=SEQ_LEN)


def daily_series(system: str, model, bundle, full_mask, extras: dict) -> dict:
    """Forward the full test window set; keep only position-269 values (A18).
    Returns per-basin daily arrays: sim, obs, prcp, tmean (+ hybrid extras)."""
    table = bundle["windows"]["test"]
    lo, hi = bundle["split_bounds"]["test"]
    n_basins = len(bundle["gauge_ids"])
    n_days = (hi - lo + 1) - FINAL_POS
    out = {k: np.full((n_basins, n_days), np.nan)
           for k in ("sim", "obs", "prcp", "tmean")}
    hyb = {k: np.full((n_basins, n_days), np.nan)
           for k in ("delta", "resid", "s_min")} if system == "hybrid_b" else {}

    for lo_i in range(0, len(table), BATCH):
        rows = np.arange(lo_i, min(lo_i + BATCH, len(table)))
        dm = None if full_mask is None else full_mask[rows]
        raw = pipeline.extract_windows(  # the ONE licensed test-window request
            bundle, "test", rows=rows, deliberate_mask=dm,
            normalize=system not in ("persistence",))
        b = train.to_tensors(raw)
        if system == "climatology":
            pred = climatology.predict(extras["table"], bundle,
                                       raw["basin_idx"], raw["start_idx"],
                                       SEQ_LEN)[:, FINAL_POS]
        elif system == "persistence":
            pred = persistence.predict(raw["q_ar"], raw["mask_flag"],
                                       extras["means"],
                                       raw["basin_idx"])[:, FINAL_POS]
        elif system == "hybrid_b":
            with torch.no_grad():
                q, diag = model(b["x"].float(), b["s"].float(),
                                b["q_ar"].float(), b["mask_flag"],
                                prcp_raw=b["prcp_raw"].float(),
                                tmean_raw=b["tmean_raw"].float(),
                                pet_raw=b["pet_raw"].float(),
                                return_diagnostics=True)
            pred = q[:, FINAL_POS].numpy()
            states = torch.stack([diag["s_snow"][:, FINAL_POS],
                                  diag["s_soil"][:, FINAL_POS],
                                  diag["s_gw"][:, FINAL_POS]], dim=1)
            hyb_vals = {"delta": diag["delta"][:, FINAL_POS].numpy(),
                        "resid": diag["resid"][:, FINAL_POS].numpy(),
                        "s_min": states.min(dim=1).values.numpy()}
        else:
            with torch.no_grad():
                pred = train.forward(model, b)[:, FINAL_POS].numpy()

        cols = raw["start_idx"].astype(int) - lo
        bs = raw["basin_idx"].astype(int)
        out["sim"][bs, cols] = pred
        out["obs"][bs, cols] = raw["y"][:, FINAL_POS]
        out["prcp"][bs, cols] = raw["prcp_raw"][:, FINAL_POS]
        out["tmean"][bs, cols] = raw["tmean_raw"][:, FINAL_POS]
        if system == "hybrid_b":
            for k, v in hyb_vals.items():
                hyb[k][bs, cols] = v

    for k, v in out.items():
        if np.isnan(v).any():
            raise RuntimeError(f"A18 daily series incomplete for {k!r}")
    out.update(hyb)
    out["dates"] = bundle["dates"][lo + FINAL_POS: hi + 1]
    return out


def basin_metrics(system: str, series: dict, bi: int,
                  thr95: metrics.Threshold, thr99: metrics.Threshold) -> dict:
    obs = series["obs"][bi]
    sim = series["sim"][bi]
    prcp = series["prcp"][bi]
    tmean = series["tmean"][bi]
    wy = metrics.water_year_ids(series["dates"])
    m: dict = {"nse": metrics.nse(obs, sim), "rmse": metrics.rmse(obs, sim),
               "log_nse": metrics.log_nse(obs, sim),
               "fhv": metrics.fhv(obs, sim),
               "cum_ratio": metrics.cumulative_ratio(sim, prcp),
               "neg_count": metrics.negative_count(sim)}
    m.update(metrics.kge(obs, sim))
    m["peak_timing"] = metrics.peak_timing_error(obs, sim, wy)
    for tag, thr in (("95", thr95), ("99", thr99)):
        pf = metrics.pod_far(obs, sim, thr)
        m[f"pod{tag}"], m[f"far{tag}"] = pf["pod"], pf["far"]
        m[f"n_events{tag}"] = pf["n_events"]
    m["recession"] = metrics.recession_violations(sim, prcp, tmean)
    if system == "hybrid_b":
        m["mass_resid_max"] = float(np.abs(series["resid"][bi]).max())
        m["neg_storage_count"] = int((series["s_min"][bi] < 0).sum())
        m["assim_flux"] = float(np.abs(series["delta"][bi]).sum())
        m["assim_intensity"] = float(np.abs(series["delta"][bi]).sum()
                                     / series["prcp"][bi].sum())
    return m


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def unit_name(system: str, seed_tag: str, pattern: str, p: float,
              ms_tag: str) -> str:
    return f"{system}_s{seed_tag}_{pattern}_p{p:g}_m{ms_tag}"


def evaluate(commit: str, ledger_row: int) -> None:
    bundle = pipeline.load()
    n_basins = len(bundle["gauge_ids"])
    gauges = bundle["gauge_ids"]
    tr_lo, tr_hi = bundle["split_bounds"]["train"]

    thresholds = {}
    for bi in range(n_basins):
        q = bundle["q"][bi, tr_lo:tr_hi + 1]
        q = q[np.isfinite(q)]
        thresholds[bi] = (
            metrics.Threshold(float(np.quantile(q, 0.95)), "train"),
            metrics.Threshold(float(np.quantile(q, 0.99)), "train"))

    lam = parse_lstm_c_lambdas(SUMMARY_MD.read_text())
    spec = build_spec(lam)
    cfg_sha = config_sha256(spec)

    UNITS_DIR.mkdir(parents=True, exist_ok=True)
    if not META_JSON.exists():
        META_JSON.write_text(json.dumps(
            {"first_ledger_row": ledger_row, "config_sha256": cfg_sha,
             "ledger_rows": [ledger_row]}, indent=1))
    else:
        meta = json.loads(META_JSON.read_text())
        if meta["config_sha256"] != cfg_sha:
            raise SystemExit("REFUSING: resume with a different config hash")
        meta["ledger_rows"].append(ledger_row)
        META_JSON.write_text(json.dumps(meta, indent=1))

    det_extras = {"climatology": {"table": climatology.fit(bundle)},
                  "persistence": {"means": persistence.train_basin_means(bundle)}}

    instances = ([(s, str(k)) for s in TRAINABLE for k in SEEDS]
                 + [(s, "det") for s in DETERMINISTIC])
    conds = conditions()
    n_windows = len(bundle["windows"]["test"])
    total_units = len(instances) * len(conds)
    done = 0
    t_first = None

    for system, seed_tag in instances:
        if system in DETERMINISTIC:
            model, extras = None, det_extras[system]
        else:
            seed = int(seed_tag)
            if system == "lstm_c":
                model = train.build_model(system, bundle, seed)
                ckpt = (train.RUNS_DIR
                        / train.run_dir_name(system, seed, lam[0], lam[1])
                        / "best.pt")
            else:
                model = train.build_model(system, bundle, seed)
                ckpt = (train.RUNS_DIR
                        / train.run_dir_name(system, seed, 0.0, 0.0) / "best.pt")
            if not ckpt.exists():
                raise SystemExit(f"REFUSING: missing checkpoint {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
            extras = {}
        for pattern, p, ms in conds:
            ms_tag = "det" if ms is None else str(ms)
            uname = unit_name(system, seed_tag, pattern, p, ms_tag)
            upath = UNITS_DIR / f"{uname}.json"
            if upath.exists():
                done += 1
                continue
            t0 = time.perf_counter()
            full_mask = condition_mask(pattern, p, ms, n_windows)
            series = daily_series(system, model, bundle, full_mask, extras)
            unit = {gauges[bi]: basin_metrics(system, series, bi,
                                              *thresholds[bi])
                    for bi in range(n_basins)}
            upath.write_text(json.dumps(unit))
            done += 1
            dt = time.perf_counter() - t0
            if t_first is None:
                t_first = dt
                print(f"[eval] first unit {uname}: {dt:.1f} s; projected total "
                      f"~{dt * total_units / 3600:.1f} h for {total_units} units "
                      "(stdout only, per §l)", flush=True)
            print(f"[eval] {done}/{total_units} {uname} ({dt:.1f} s)", flush=True)

    # assemble
    result: dict = {"meta": {"git_commit": commit, "config_sha256": cfg_sha,
                             "ledger_rows": json.loads(
                                 META_JSON.read_text())["ledger_rows"],
                             "spec": spec},
                    "metrics": {}}
    for system, seed_tag in instances:
        for pattern, p, ms in conds:
            ms_tag = "det" if ms is None else str(ms)
            uname = unit_name(system, seed_tag, pattern, p, ms_tag)
            unit = json.loads((UNITS_DIR / f"{uname}.json").read_text())
            # A20 ruling 8: the 897 unit files stored before the amendment
            # predate the kge_defined/peak_defined flags. Stored unit files
            # are never edited; at assembly, a record missing a flag gets it
            # DERIVED from the values it already recorded (isfinite(r),
            # isfinite(mean_abs_lag_days)) rather than assumed True/False.
            # This is a derivation, not a guess: the A20 audit of all 897
            # completed units (docs/design_amendment_A20.md) found zero that
            # took the degenerate branch, so the derived flags reproduce
            # what a post-A20 run would have written. No numeric value
            # changes.
            for record in unit.values():
                if "kge_defined" not in record:
                    record["kge_defined"] = bool(np.isfinite(record["r"]))
                pt = record.get("peak_timing")
                if pt is not None and "peak_defined" not in pt:
                    pt["peak_defined"] = bool(
                        np.isfinite(pt["mean_abs_lag_days"]))
            (result["metrics"].setdefault(system, {})
             .setdefault(seed_tag, {}).setdefault(pattern, {})
             .setdefault(f"{p:.1f}", {}))[ms_tag] = unit
    OUT_JSON.write_text(json.dumps(result, indent=1))
    print(f"[eval] wrote {OUT_JSON}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--reason",
                    default="T-009 pre-registered evaluation grid")
    a = ap.parse_args(argv)

    def _append(commit: str) -> int:
        reason = a.reason
        if META_JSON.exists():
            first = json.loads(META_JSON.read_text())["first_ledger_row"]
            reason = f"{reason} (resume of row {first})"
        lam = parse_lstm_c_lambdas(SUMMARY_MD.read_text())
        cfg_sha = config_sha256(build_spec(lam))
        return append_ledger_row(
            commit, cfg_sha,
            "7 systems (5 trainable x 3 seeds + 2 deterministic)",
            "iid+block p=0.0-1.0 (20 conditions), mask seeds 1000-1002",
            reason)

    run_gated(a.confirm_final, git_head, git_porcelain, _append, evaluate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
