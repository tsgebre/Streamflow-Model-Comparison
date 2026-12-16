#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""R1-002 AC2/AC3: functional reproduction of sampled evaluation units.

Re-derives pre-declared evaluation units from today's checkpoints through the
COMMITTED evaluation code path — every step below is an import from
src/evaluate_test.py (daily_series, basin_metrics, condition_mask, unit_name,
parse_lstm_c_lambdas) or its shared modules (train, pipeline, metrics,
models.*). No metric logic is reimplemented. Nothing is written into runs/ or
results/; stored unit files are opened read-only.

Comparison per unit:
  * byte-identity: stored unit-file bytes vs json.dumps(recomputed) — the
    exact serialization evaluate_test.evaluate() used;
  * if not byte-identical: recursive numeric comparison over every basin and
    metric leaf, reporting the max |diff| per metric and the key-set delta
    (pre-A20 stored units lack kge_defined/peak_defined by design — A20
    ruling 8);
  * cross-check vs the assembled results/test_metrics.json slice for the same
    unit (closing the chain checkpoint -> unit file -> assembled artifact).

--wrong-checkpoint SYSTEM:SEED:CKPT_PATH deliberately loads the wrong bytes
for the falsifiability demonstration (AC3): the run must then FAIL.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import evaluate_test as ev  # noqa: E402
import metrics  # noqa: E402
import train  # noqa: E402
from data import pipeline  # noqa: E402
from models import climatology, persistence  # noqa: E402

# Flattened key paths of the two A20-ruling-8 flags: pre-A20 stored unit
# files (units 1-897) legitimately lack exactly these (kge_defined is
# top-level; peak_defined is nested inside the peak_timing dict).
A20_KEYS = {"kge_defined", "peak_timing.peak_defined"}


def numeric_leaves(d, prefix=""):
    """Flatten a unit record to {path: value} over numeric/bool/None leaves."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(numeric_leaves(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(numeric_leaves(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def compare_units(stored: dict, recomputed: dict) -> dict:
    """Recursive comparison; returns summary dict."""
    diffs = {}          # metric path (basin stripped) -> max abs diff
    exact = True
    missing_in_stored = set()
    extra_in_stored = set()
    for gauge in recomputed:
        s_rec = numeric_leaves(stored.get(gauge, {}))
        r_rec = numeric_leaves(recomputed[gauge])
        for path in r_rec:
            # strip trailing per-year list indices for aggregation
            key = path.split("[")[0]
            if path not in s_rec:
                missing_in_stored.add(key)
                continue
            a, b = s_rec[path], r_rec[path]
            if a is None or b is None or isinstance(a, (bool, str)):
                if a != b:
                    exact = False
                    diffs[key] = "value-class mismatch"
                continue
            fa, fb = float(a), float(b)
            if math.isnan(fa) and math.isnan(fb):
                continue
            d = abs(fa - fb)
            if d != 0:
                exact = False
            diffs[key] = max(diffs.get(key, 0.0), d)
        for path in s_rec:
            if path not in r_rec:
                extra_in_stored.add(path.split("[")[0])
    return {"numerically_exact": exact,
            "max_diffs_nonzero": {k: v for k, v in diffs.items()
                                  if v not in (0.0,)},
            "missing_in_stored": sorted(missing_in_stored),
            "extra_in_stored": sorted(extra_in_stored)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("units", nargs="+",
                    help="unit names, e.g. lstm_f_s0_shared_p0_mdet")
    ap.add_argument("--wrong-checkpoint", default=None,
                    help="SYSTEM:SEED:CKPT_PATH — deliberately load these "
                         "bytes instead (falsifiability demo)")
    a = ap.parse_args()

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
    lam = ev.parse_lstm_c_lambdas(ev.SUMMARY_MD.read_text())
    n_windows = len(bundle["windows"]["test"])
    det_extras = {"climatology": {"table": climatology.fit(bundle)},
                  "persistence": {"means": persistence.train_basin_means(bundle)}}

    wrong = None
    if a.wrong_checkpoint:
        sysname, seed, path = a.wrong_checkpoint.split(":", 2)
        wrong = (sysname, seed, Path(path))

    models_cache: dict = {}
    n_fail = 0
    for uname in a.units:
        # parse unit name back to (system, seed, pattern, p, mask seed)
        m = __import__("re").fullmatch(
            r"(\w+?)_s(\w+)_(iid|block|shared)_p([\d.]+)_m(\w+)", uname)
        if not m:
            print(f"[FAIL] cannot parse unit name {uname}")
            n_fail += 1
            continue
        system, seed_tag, pattern, p_s, ms_tag = m.groups()
        p = float(p_s)
        ms = None if ms_tag == "det" else int(ms_tag)
        assert ev.unit_name(system, seed_tag, pattern, p, ms_tag) == uname

        key = (system, seed_tag)
        if key not in models_cache:
            if system in ev.DETERMINISTIC:
                models_cache[key] = (None, det_extras[system], "no checkpoint "
                                     "(deterministic system)")
            else:
                seed = int(seed_tag)
                if system == "lstm_c":       # mirrors evaluate_test.py:371-379
                    ckpt = (train.RUNS_DIR
                            / train.run_dir_name(system, seed, lam[0], lam[1])
                            / "best.pt")
                else:
                    ckpt = (train.RUNS_DIR
                            / train.run_dir_name(system, seed, 0.0, 0.0)
                            / "best.pt")
                if wrong and wrong[0] == system and wrong[1] == seed_tag:
                    print(f"[DEMO] substituting WRONG checkpoint for "
                          f"{system} s{seed_tag}: {wrong[2]}")
                    ckpt = wrong[2]
                model = train.build_model(system, bundle, seed)
                model.load_state_dict(torch.load(ckpt, map_location="cpu"))
                model.eval()
                models_cache[key] = (model, {}, str(ckpt))
        model, extras, ckpt_used = models_cache[key]

        t0 = time.perf_counter()
        full_mask = ev.condition_mask(pattern, p, ms, n_windows)
        series = ev.daily_series(system, model, bundle, full_mask, extras)
        recomputed = {gauges[bi]: ev.basin_metrics(system, series, bi,
                                                   *thresholds[bi])
                      for bi in range(n_basins)}
        dt = time.perf_counter() - t0

        stored_path = ev.UNITS_DIR / f"{uname}.json"
        stored_bytes = stored_path.read_bytes()
        recomputed_bytes = json.dumps(recomputed).encode()
        bit_identical = stored_bytes == recomputed_bytes
        stored = json.loads(stored_bytes)
        cmp = compare_units(stored, recomputed)

        # chain check: stored unit vs assembled test_metrics.json slice
        tm = json.loads((ev.RESULTS_DIR / "test_metrics.json").read_text())
        slice_ = tm["metrics"][system][seed_tag][pattern][f"{p:.1f}"][ms_tag]
        cmp_asm = compare_units(slice_, recomputed)

        ok = cmp["numerically_exact"] and (
            not cmp["missing_in_stored"]
            or set(cmp["missing_in_stored"]) <= A20_KEYS)
        status = "PASS" if ok else "FAIL"
        if not ok:
            n_fail += 1
        print(f"[{status}] {uname}  ({dt:.1f} s)")
        print(f"    checkpoint: {ckpt_used}")
        print(f"    byte-identical to stored unit file: {bit_identical}")
        if cmp["missing_in_stored"]:
            tag = ("expected A20 schema gap (pre-A20 unit)"
                   if set(cmp["missing_in_stored"]) <= A20_KEYS
                   else "UNEXPECTED missing keys")
            print(f"    keys absent in stored file: {cmp['missing_in_stored']}"
                  f" -- {tag}")
        if cmp["extra_in_stored"]:
            print(f"    keys only in stored file: {cmp['extra_in_stored']}")
        if cmp["numerically_exact"]:
            print("    all shared numeric leaves EXACTLY equal "
                  f"(30 basins, {len(numeric_leaves(recomputed[gauges[0]]))} "
                  "leaves/basin)")
        else:
            print("    NUMERIC MISMATCH — max |diff| per metric (nonzero only):")
            for k, v in sorted(cmp["max_diffs_nonzero"].items()):
                print(f"        {k}: {v}")
        print(f"    assembled test_metrics.json slice numerically exact: "
              f"{cmp_asm['numerically_exact']}")
        sys.stdout.flush()

    print(f"\nRESULT: {'ALL UNITS REPRODUCED' if n_fail == 0 else f'{n_fail} FAILURES'}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
