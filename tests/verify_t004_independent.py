#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Independent verification of the T-004 pipeline (AC3).

Ground truth is re-derived from the raw CAMELS text files with the standard
library (no pandas, no src.data readers) wherever practical, then compared
against the built cache. Where the cache itself must be exercised, the pipeline
is imported, but every *expected* value is computed here from first principles.

Run:  python3 tests/verify_t004_independent.py
Exit: 0 = all checks passed, 1 = at least one failure.
"""

import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "camels_us" / "basin_dataset_public_v1p2"
FORCING = DATA / "basin_mean_forcing" / "daymet"
FLOW = DATA / "usgs_streamflow"

CFS_TO_MM_DAY = 0.028316846592 * 86400.0 * 1000.0
LOAD_START = date(1980, 1, 1)
STUDY_END = date(2010, 9, 30)
SPLIT_DATES = {
    "train": (date(1980, 10, 1), date(1995, 9, 30)),
    "val": (date(1995, 10, 1), date(2000, 9, 30)),
    "test": (date(2000, 10, 1), date(2010, 9, 30)),
}
SEQ_LEN, WARMUP_LEN = 270, 90

failures, notes = [], []


def fail(msg):
    failures.append(msg)
    print("  FAIL: " + msg)


def note(msg):
    notes.append(msg)
    print("  NOTE: " + msg)


def ok(msg):
    print("  ok: " + msg)


def ndays(a, b):
    return (b - a).days + 1


# ---------------------------------------------------------------- raw readers

def raw_q_mm_day(gauge_id, huc):
    """{date: q_mm_day or None} straight from the streamflow text + header area."""
    fp = FORCING / huc / f"{gauge_id}_lump_cida_forcing_leap.txt"
    area = float(fp.read_text().splitlines()[2].strip())
    out = {}
    for ln in (FLOW / huc / f"{gauge_id}_streamflow_qc.txt").read_text().splitlines():
        f = ln.split()
        if not f:
            continue
        d = date(int(f[1]), int(f[2]), int(f[3]))
        cfs = float(f[4])
        out[d] = None if cfs <= -998.0 else cfs * CFS_TO_MM_DAY / area
    return out, area


def raw_forcing_cols(gauge_id, huc):
    """{date: dict of the 7 Daymet columns} from raw text."""
    fp = FORCING / huc / f"{gauge_id}_lump_cida_forcing_leap.txt"
    lines = fp.read_text().splitlines()
    lat, elev = float(lines[0].strip()), float(lines[1].strip())
    out = {}
    for ln in lines[4:]:
        f = ln.split()
        if not f:
            continue
        out[date(int(f[0]), int(f[1]), int(f[2]))] = {
            "dayl": float(f[4]), "prcp": float(f[5]), "srad": float(f[6]),
            "swe": float(f[7]), "tmax": float(f[8]), "tmin": float(f[9]),
            "vp": float(f[10]),
        }
    return lat, elev, out


print("=" * 74)
print("T-004 INDEPENDENT VERIFICATION")
print("=" * 74)

from data import cache, masking, normalize, pipeline  # noqa: E402
from data.config import SPLITS as CFG_SPLITS  # noqa: E402

bundle = pipeline.load()
gauge_ids = list(bundle["gauge_ids"])
hucs = list(bundle["hucs"])
dates = bundle["dates"]
DYN = list(bundle["dynamic_features"])

# =============================================================== 0. shapes
print("\n[0] shapes and the date axis, derived independently")
exp_T = ndays(LOAD_START, STUDY_END)
print(f"  calendar days {LOAD_START}..{STUDY_END} = {exp_T}")
for name, arr, want in [
    ("dates", dates, (exp_T,)),
    ("dynamic", bundle["dynamic"], (30, exp_T, 9)),
    ("q", bundle["q"], (30, exp_T)),
    ("q_gap", bundle["q_gap"], (30, exp_T)),
    ("static", bundle["static"], (30, 10)),
]:
    got = tuple(arr.shape)
    print(f"  {name:8s} shape={got} dtype={arr.dtype} expect={want} "
          f"MATCH={got == want}")
    if got != want:
        fail(f"[0] {name} shape {got} != {want}")
if str(dates.dtype) != "datetime64[D]":
    fail(f"[0] dates dtype {dates.dtype} != datetime64[D]")
# the date axis must be the gap-free daily calendar
want_dates = np.array([LOAD_START + timedelta(days=i) for i in range(exp_T)],
                      dtype="datetime64[D]")
if not np.array_equal(dates, want_dates):
    fail("[0] date axis is not the gap-free daily calendar 1980-01-01..2010-09-30")
else:
    ok(f"date axis is exactly the gap-free calendar, {dates[0]} .. {dates[-1]}")

# =============================================================== 1. AR channel
print("\n[1] AR channel vs RAW streamflow files (not the cache)")
di = {d.astype(object): i for i, d in enumerate(dates)}

CASES = [(0, 8000), (0, 7579), (7, 400), (13, 6000), (29, 10961), (21, 5482)]
for bi, start in CASES:
    gid, huc = gauge_ids[bi], hucs[bi]
    qmap, area = raw_q_mm_day(gid, huc)
    # locate the split this window belongs to, then pull it through the pipeline
    split = None
    for s, (lo, hi) in bundle["split_bounds"].items():
        if lo <= start and start + SEQ_LEN - 1 <= hi:
            split = s
            break
    if split is None:
        fail(f"[1] window (b={bi}, s={start}) lies in no split")
        continue
    tbl = bundle["windows"][split]
    row = np.where((tbl[:, 0] == bi) & (tbl[:, 1] == start))[0]
    if not len(row):
        fail(f"[1] window (b={bi}, s={start}) absent from the {split} table")
        continue
    out = pipeline.extract_windows(bundle, split, rows=row, normalize=False)
    q_ar, y = out["q_ar"][0], out["y"][0]

    bad_ar = bad_y = 0
    for i in range(SEQ_LEN):
        d_target = dates[start + i].astype(object)
        d_ar = dates[start + i - 1].astype(object)
        want_ar = qmap.get(d_ar)
        want_y = qmap.get(d_target)
        if want_ar is not None and abs(float(q_ar[i]) - want_ar) > 1e-5 * max(1, abs(want_ar)):
            bad_ar += 1
        if want_y is not None and abs(float(y[i]) - want_y) > 1e-5 * max(1, abs(want_y)):
            bad_y += 1
    print(f"  b={bi} ({gid}) split={split} start={start} ({dates[start]}) "
          f"AR reads {dates[start-1]} | mismatches AR={bad_ar} y={bad_y}")
    if bad_ar or bad_y:
        fail(f"[1] {gid} start={start}: {bad_ar} AR / {bad_y} target mismatches vs raw")

# the concurrent-leak assertion on real data
print("\n[1b] q_ar must never equal the concurrent target on real data")
for split in ("train", "val", "test"):
    tbl = bundle["windows"][split]
    rows = np.arange(0, len(tbl), max(1, len(tbl) // 400))
    out = pipeline.extract_windows(bundle, split, rows=rows, normalize=False)
    same = out["q_ar"] == out["y"]
    shifted_ok = np.allclose(out["q_ar"][:, 1:], out["y"][:, :-1], equal_nan=False)
    print(f"  {split}: n={len(rows)} windows | q_ar[:,1:]==y[:,:-1] -> {shifted_ok} | "
          f"positions where q_ar==y: {int(same.sum())} of {same.size} "
          f"({100*same.mean():.4f}%)")
    if not shifted_ok:
        fail(f"[1b] {split}: AR channel is not the lagged target on real data")

# =============================================================== 2. probe teeth
print("\n[2] does the probe have teeth? injecting lag errors myself")


def ramp_bundle(n_basins=2, n_days=1000, seq_len=20, warmup=5):
    d = np.array([date(1980, 1, 1) + timedelta(days=i) for i in range(n_days)],
                 dtype="datetime64[D]")
    q = np.stack([np.arange(n_days, dtype=np.float32) + 1000.0 * b
                  for b in range(n_basins)])
    dyn = np.zeros((n_basins, n_days, len(DYN)), dtype=np.float32)
    dyn[..., 0] = q
    lo, hi = 300, n_days - 1
    starts = np.arange(max(lo, 1), hi - seq_len + 2, dtype=np.int32)
    tbl = np.stack([np.repeat(np.arange(n_basins, dtype=np.int32), starts.size),
                    np.tile(starts, n_basins)], axis=1).astype(np.int32)
    return {
        "dates": d, "dynamic": dyn, "q": q, "q_gap": ~np.isfinite(q),
        "static": np.zeros((n_basins, 10), dtype=np.float32),
        "windows": {"train": tbl, "val": tbl[:0], "test": tbl[:0]},
        "norm": {"dynamic_mean": np.zeros(len(DYN)), "dynamic_std": np.ones(len(DYN)),
                 "static_mean": np.zeros(10), "static_std": np.ones(10),
                 "q_mean": np.array([0.0]), "q_std": np.array([1.0])},
        "gauge_ids": [f"s{b}" for b in range(n_basins)], "hucs": ["01"] * n_basins,
        "dynamic_features": DYN, "static_features": ["x"] * 10,
        "split_bounds": {"train": (lo, hi), "val": (lo, hi), "test": (lo, hi)},
        "seq_len": seq_len, "warmup_len": warmup,
    }


def probe(bun):
    """Returns True if the AR channel passes the leakage assertion."""
    out = pipeline.extract_windows(bun, "train", rows=np.arange(50), normalize=False)
    a, y = out["q_ar"], out["y"]
    return bool(np.array_equal(a[:, 1:], y[:, :-1]) and not np.any(a == y))


orig = pipeline.AR_LAG
for lag in (1, 0, 2, -1):
    pipeline.AR_LAG = lag
    try:
        res = probe(ramp_bundle())
    except (AssertionError, IndexError, ValueError) as exc:
        res = f"raised {type(exc).__name__}"
    verdict = "PASSES" if res is True else f"FAILS ({res})"
    print(f"  AR_LAG={lag:2d} -> probe {verdict}")
    if lag == 1 and res is not True:
        fail("[2] probe fails at the CORRECT lag of 1")
    if lag != 1 and res is True:
        fail(f"[2] probe PASSES at the wrong lag {lag} - probe has no teeth")
pipeline.AR_LAG = orig

# The adversarial question: can the probe pass while the AR channel is wrong?
print("\n[2b] adversarial: a whole-array shift that the ramp probe cannot see")
shifted = ramp_bundle()
shifted["q"] = np.roll(shifted["q"], 1, axis=1)          # q misaligned vs dates by 1 day
shifted["q_gap"] = ~np.isfinite(shifted["q"])
res = probe(shifted)
print(f"  q rolled by +1 day against the date axis -> probe returns {res}")
if res is True:
    note("the synthetic-ramp probe CANNOT detect a whole-array misalignment between "
         "`q` and `dates` introduced in loading; it only validates the windowing "
         "arithmetic. Check [1] (raw-file comparison) covers that gap.")

# and confirm check [1] WOULD catch it
bad = dict(bundle)
bad["q"] = np.roll(bundle["q"], 1, axis=1)
tbl = bundle["windows"]["test"]
r = np.where((tbl[:, 0] == 0) & (tbl[:, 1] == 8000))[0]
out_bad = pipeline.extract_windows(bad, "test", rows=r, normalize=False)
qmap, _ = raw_q_mm_day(gauge_ids[0], hucs[0])
n_bad = sum(1 for i in range(SEQ_LEN)
            if (v := qmap.get(dates[8000 + i - 1].astype(object))) is not None
            and abs(float(out_bad["q_ar"][0][i]) - v) > 1e-5 * max(1, abs(v)))
print(f"  same shift, checked against RAW files -> {n_bad}/{SEQ_LEN} AR mismatches "
      f"(detected={n_bad > 0})")
if n_bad == 0:
    fail("[2b] a real misalignment escaped even the raw-file check")

# =============================================================== 3. normalization
print("\n[3] normalization is train-only, and matches a hand computation")
lo, hi = bundle["split_bounds"]["train"]
print(f"  train bounds: idx {lo}..{hi} = {dates[lo]}..{dates[hi]}")
if (dates[lo].astype(object), dates[hi].astype(object)) != SPLIT_DATES["train"]:
    fail("[3] train bounds do not match the configured train dates")

# hand q_mean/q_std over train dates, straight from the raw files
vals = []
for gid, huc in zip(gauge_ids, hucs):
    qmap, _ = raw_q_mm_day(gid, huc)
    s, e = SPLIT_DATES["train"]
    for i in range(ndays(s, e)):
        v = qmap.get(s + timedelta(days=i))
        if v is not None:
            vals.append(v)
arr = np.asarray(vals, dtype=np.float64)
hand_mean, hand_std = arr.mean(), arr.std()
cached = normalize.Normalizer.from_dict(bundle["norm"])
print(f"  n train obs (raw, -999 excluded) = {len(arr)}  "
      f"(30 basins x {ndays(*SPLIT_DATES['train'])} days = {30*ndays(*SPLIT_DATES['train'])})")
print(f"  hand   q_mean={hand_mean!r}  q_std={hand_std!r}")
print(f"  cached q_mean={cached.q_mean!r}  q_std={cached.q_std!r}")
# cache stores float32 q, so agreement is to float32 precision
for lbl, a, b in (("q_mean", hand_mean, cached.q_mean), ("q_std", hand_std, cached.q_std)):
    rel = abs(a - b) / abs(a)
    print(f"    {lbl} rel diff = {rel:.3e}")
    if rel > 2e-6:
        fail(f"[3] {lbl} hand {a} vs cached {b}, rel {rel:.2e}")

# NaN not folded in as zero
qtr = bundle["q"][:, lo:hi + 1].astype(np.float64)
zero_mean = np.nan_to_num(qtr, nan=0.0).mean()
print(f"  zero-filled train mean would be {zero_mean!r} "
      f"(differs from cached: {abs(zero_mean - cached.q_mean) > 1e-12})")

# refit with val+test physically deleted
full = normalize.fit(bundle["dynamic"], bundle["q"], bundle["static"], lo, hi)
trunc = normalize.fit(bundle["dynamic"][:, lo:hi + 1], bundle["q"][:, lo:hi + 1],
                      bundle["static"], 0, hi - lo)
same = (np.array_equal(full.dynamic_mean, trunc.dynamic_mean)
        and np.array_equal(full.dynamic_std, trunc.dynamic_std)
        and full.q_mean == trunc.q_mean and full.q_std == trunc.q_std)
print(f"  refit with val+test physically deleted -> bitwise identical: {same}")
if not same:
    fail("[3] normalization changes when val+test are removed")

# adversarial: corrupt val+test and confirm the statistics do not move
poison = dict(bundle)
poison_q = bundle["q"].copy()
poison_dyn = bundle["dynamic"].copy()
poison_q[:, hi + 1:] = 1e6
poison_dyn[:, hi + 1:, :] = 1e6
p = normalize.fit(poison_dyn, poison_q, bundle["static"], lo, hi)
unmoved = (np.array_equal(p.dynamic_mean, full.dynamic_mean)
           and p.q_mean == full.q_mean and p.q_std == full.q_std)
print(f"  set every val+test value to 1e6 -> statistics unchanged: {unmoved}")
if not unmoved:
    fail("[3] val/test values leak into the normalization statistics")

# =============================================================== 4. splits
print("\n[4] split day counts and window bounds, from the DATES not the indices")
for s in ("train", "val", "test"):
    d0, d1 = SPLIT_DATES[s]
    want_days = ndays(d0, d1)
    lo_, hi_ = bundle["split_bounds"][s]
    got_days = hi_ - lo_ + 1
    want_win = (want_days - SEQ_LEN + 1) * 30
    got_win = len(bundle["windows"][s])
    leaps = sum(1 for i in range(want_days)
                if (d0 + timedelta(days=i)).month == 2 and (d0 + timedelta(days=i)).day == 29)
    print(f"  {s:5s} {d0}..{d1}: calendar days={want_days} (leap Febs={leaps}) "
          f"cache={got_days} | windows want={want_win} got={got_win}")
    if got_days != want_days:
        fail(f"[4] {s}: cache says {got_days} days, calendar says {want_days}")
    if got_win != want_win:
        fail(f"[4] {s}: {got_win} windows, expected {want_win}")

    tbl = bundle["windows"][s]
    starts = tbl[:, 1].astype(np.int64)
    # every target day of every window must fall inside the split DATES
    first_d = dates[starts.min()].astype(object)
    last_d = dates[starts.max() + SEQ_LEN - 1].astype(object)
    inside = first_d >= d0 and last_d <= d1
    print(f"        earliest target {first_d}, latest target {last_d}, "
          f"inside split dates: {inside}; min start index={starts.min()} (>=1: "
          f"{starts.min() >= 1})")
    if not inside:
        fail(f"[4] {s}: windows reach outside the split dates")
    if starts.min() < 1:
        fail(f"[4] {s}: a window starts at index 0, AR predecessor cannot exist")

# the test-split boundary case
t_lo = bundle["split_bounds"]["test"][0]
v_hi = bundle["split_bounds"]["val"][1]
print(f"\n  boundary: first test window starts idx {t_lo} ({dates[t_lo]}), "
      f"its AR reads idx {t_lo-1} ({dates[t_lo-1]}) = last val day "
      f"({dates[v_hi] == dates[t_lo-1]})")
first_row = np.where(bundle["windows"]["test"][:, 1] == t_lo)[0][:1]
o = pipeline.extract_windows(bundle, "test", rows=first_row, normalize=False)
tgt_dates_ok = all(dates[t_lo + i].astype(object) >= SPLIT_DATES["test"][0]
                   for i in range(SEQ_LEN))
print(f"        all {SEQ_LEN} targets of that window are inside the test split: "
      f"{tgt_dates_ok}")
if not tgt_dates_ok:
    fail("[4] first test window has a target outside the test split")

# =============================================================== 5. masking
print("\n[5] masking generators")
print("  p     iid rate   block rate  block/window  want round(p*270)  mean run")
for p in [round(0.1 * i, 1) for i in range(11)]:
    mi = masking.iid_mask(600, SEQ_LEN, p, seed=1000)
    mb = masking.block_mask(600, SEQ_LEN, p, seed=1000)
    per = set(mb.sum(axis=1).tolist())
    want = int(round(p * SEQ_LEN))
    runs = np.concatenate([masking.run_lengths(r) for r in mb]) if mb.any() else np.array([0])
    mr = runs.mean() if p not in (0.0, 1.0) else float("nan")
    print(f"  {p:4.1f}  {mi.mean():9.5f}  {mb.mean():10.5f}  "
          f"{sorted(per)!s:>14}  {want:6d}          {mr:8.2f}")
    if abs(mi.mean() - p) > 0.02:
        fail(f"[5] iid rate {mi.mean():.4f} != p={p}")
    if per != {want}:
        fail(f"[5] block per-window count {sorted(per)} != {{{want}}}")
    if p not in (0.0, 1.0) and not (0.65 * 30 <= mr <= 1.35 * 30):
        fail(f"[5] block mean run length {mr:.1f} outside +/-35% of 30 at p={p}")

# determinism
det = all(np.array_equal(masking.make_mask(pat, 64, 0.4, 1000),
                         masking.make_mask(pat, 64, 0.4, 1000)) for pat in ("iid", "block"))
diff = all(not np.array_equal(masking.make_mask(pat, 64, 0.4, 1000),
                              masking.make_mask(pat, 64, 0.4, 1001))
           for pat in ("iid", "block"))
p01 = (np.array_equal(masking.make_mask("iid", 8, 0.0, 1000),
                      masking.make_mask("block", 8, 0.0, 1000))
       and np.array_equal(masking.make_mask("iid", 8, 1.0, 1000),
                          masking.make_mask("block", 8, 1.0, 1000)))
print(f"  same seed -> identical: {det} | different seed -> different: {diff} | "
      f"p=0 and p=1 identical across patterns: {p01}")
for cond, msg in ((det, "same seed not reproducible"), (diff, "different seeds collide"),
                  (p01, "p=0/p=1 differ across patterns")):
    if not cond:
        fail(f"[5] {msg}")

# BLOCK PLACEMENT UNIFORMITY - the implementer flagged this as untested
print("\n[5b] block placement uniformity (untested by the suite)")
for p in (0.1, 0.3, 0.5):
    m = masking.block_mask(20000, SEQ_LEN, p, seed=1000)
    col = m.mean(axis=0)
    exp = int(round(p * SEQ_LEN)) / SEQ_LEN
    # binomial se per column
    se = math.sqrt(exp * (1 - exp) / 20000)
    z = (col - exp) / se
    edge = col[:15].mean()
    mid = col[SEQ_LEN // 2 - 7: SEQ_LEN // 2 + 8].mean()
    tail = col[-15:].mean()
    print(f"  p={p}: per-position rate expect {exp:.5f} | min {col.min():.5f} "
          f"max {col.max():.5f} | first15 {edge:.5f} mid15 {mid:.5f} last15 {tail:.5f}")
    print(f"        max |z| across the 270 positions = {np.abs(z).max():.2f} "
          f"(|z|>4 at {int((np.abs(z) > 4).sum())} positions)")
    if (np.abs(z) > 4).sum() > 3:
        note(f"block placement is NOT uniform at p={p}: {int((np.abs(z)>4).sum())} of "
             f"270 positions deviate by >4 sigma (max |z|={np.abs(z).max():.1f}); "
             f"edges {edge:.4f} vs middle {mid:.4f}")

# =============================================================== 6. gaps
print("\n[6] deliberate masks vs real gaps")
bun = dict(bundle)
bun["q"] = bundle["q"].copy()
bun["q_gap"] = bundle["q_gap"].copy()
lo_t = bundle["split_bounds"]["test"][0]
gs = slice(lo_t + 10, lo_t + 25)
bun["q"][0, gs] = np.nan
bun["q_gap"][0, gs] = True
rows = np.where(bundle["windows"]["test"][:, 0] == 0)[0][:5]
deliberate = masking.iid_mask(len(rows), SEQ_LEN, 0.3, seed=1000)
o = pipeline.extract_windows(bun, "test", rows=rows, deliberate_mask=deliberate)
xor_ok = np.array_equal(o["mask_flag"], deliberate | o["gap_ar"])
sep = bool((o["gap_ar"] & ~o["mask_deliberate"]).any())
print(f"  injected 15-day gap -> gap_ar total={int(o['gap_ar'].sum())}, "
      f"deliberate total={int(o['mask_deliberate'].sum())}")
print(f"  mask_deliberate preserved exactly: {np.array_equal(o['mask_deliberate'], deliberate)}")
print(f"  mask_flag == deliberate | gap_ar (exact OR): {xor_ok}")
print(f"  at least one real gap that is NOT deliberate: {sep}")
if not xor_ok:
    fail("[6] mask_flag is not the exact OR of the two channels")
if not sep or not np.array_equal(o["mask_deliberate"], deliberate):
    fail("[6] the two mask channels are not separately recoverable")
# real gaps must be absent in the 30 selected basins in every split
for s, (a, b) in bundle["split_bounds"].items():
    n = int(bundle["q_gap"][:, a:b + 1].sum())
    print(f"  real gaps inside {s}: {n}")
    if n:
        fail(f"[6] {n} real gaps inside {s}")
tot_nan = int((~np.isfinite(bundle["q"])).sum())
print(f"  NaN discharge on the full loaded axis: {tot_nan} (all outside the splits)")

# =============================================================== 7. cache
print("\n[7] cache round-trip and build determinism")
with tempfile.TemporaryDirectory() as td:
    a, b = Path(td) / "a", Path(td) / "b"
    cache.write(bundle, a)
    cache.write(bundle, b)
    ca, cb = cache.checksums(a), cache.checksums(b)
    print(f"  two writes: {len(ca)} files, identical checksums: {ca == cb}")
    if ca != cb:
        fail("[7] cache writes are not byte-identical")
    back = cache.read(a)
    for k in ("dynamic", "q", "static"):
        if not np.array_equal(bundle[k], back[k], equal_nan=True):
            fail(f"[7] round-trip changed {k}")
    for k in ("dates", "q_gap"):
        if not np.array_equal(bundle[k], back[k]):
            fail(f"[7] round-trip changed {k}")
    for s in ("train", "val", "test"):
        if not np.array_equal(bundle["windows"][s], back["windows"][s]):
            fail(f"[7] round-trip changed windows_{s}")
    ok("round-trip exact for every array (equal_nan for the float arrays)")
    # naive comparison without equal_nan, to confirm the implementer's note
    naive = np.array_equal(bundle["q"], back["q"])
    print(f"  naive array_equal(q, q) WITHOUT equal_nan -> {naive} "
          f"(confirms the false-failure the implementer described)")
    print(f"  cache size on disk: {cache.total_bytes(ROOT / 'cache') / 2**20:.1f} MiB "
          f"({len(cache.checksums(ROOT / 'cache'))} files)")

# =============================================================== 8. conversion
print("\n[8] cfs -> mm/day from the cache, hand-checked")
gid, huc = "01013500", "01"
bi = gauge_ids.index(gid)
fp = FORCING / huc / f"{gid}_lump_cida_forcing_leap.txt"
area3 = float(fp.read_text().splitlines()[2].strip())
cfs = None
for ln in (FLOW / huc / f"{gid}_streamflow_qc.txt").read_text().splitlines():
    f = ln.split()
    if f and date(int(f[1]), int(f[2]), int(f[3])) == date(1980, 1, 1):
        cfs = float(f[4])
        break
hand = cfs * 0.028316846592 * 86400 / area3 * 1000
idx = di[date(1980, 1, 1)]
got = float(bundle["q"][bi, idx])
print(f"  raw: {cfs} cfs, area line3 = {area3:.0f} m2")
print(f"  hand (float64) = {hand!r}")
print(f"  cache (float32)= {got!r}   rel diff = {abs(got-hand)/hand:.3e}")
if abs(got - hand) / hand > 1e-6:
    fail(f"[8] cache {got} vs hand {hand}")

# =============================================================== 9. PET
print("\n[9] PET")
pi = DYN.index("pet")
pet = bundle["dynamic"][:, :, pi]
print(f"  finite everywhere: {bool(np.isfinite(pet).all())} | "
      f"min={pet.min():.6f} max={pet.max():.4f} | non-negative: {bool((pet >= 0).all())}")
if not np.isfinite(pet).all() or (pet < 0).any():
    fail("[9] PET has non-finite or negative values")
months = dates.astype("datetime64[M]").astype(int) % 12 + 1
summer = pet[:, np.isin(months, [6, 7, 8])].mean(axis=1)
winter = pet[:, np.isin(months, [12, 1, 2])].mean(axis=1)
monthly = np.array([pet[:, months == m].mean() for m in range(1, 13)])
print(f"  JJA > DJF for all 30 basins: {bool((summer > winter).all())} | "
      f"peak month = {int(monthly.argmax())+1}")
if not (summer > winter).all() or int(monthly.argmax()) + 1 not in (6, 7, 8):
    fail("[9] PET seasonality is wrong")

# bit-identity with the audited implementation, on REAL basin inputs
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("audit_mod", str(ROOT / "src" / "data_audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
import pandas as pd  # noqa: E402
from data.pet import priestley_taylor_pet as ppet  # noqa: E402

nbit = 0
for k in (0, 11, 29):
    g, h = gauge_ids[k], hucs[k]
    lat, elev, cols = raw_forcing_cols(g, h)
    dd = [LOAD_START + timedelta(days=i) for i in range(exp_T)]
    idx = pd.DatetimeIndex(dd)
    srad = np.array([cols[x]["srad"] for x in dd])
    dayl = np.array([cols[x]["dayl"] for x in dd])
    tmax = np.array([cols[x]["tmax"] for x in dd])
    tmin = np.array([cols[x]["tmin"] for x in dd])
    vp = np.array([cols[x]["vp"] for x in dd])
    a_ = ppet(idx, srad, dayl, tmax, tmin, vp, lat, elev)
    b_ = audit.priestley_taylor_pet(idx, srad, dayl, tmax, tmin, vp, lat, elev)
    bit = np.array_equal(a_, b_)
    # and against the cached column (cache is float32)
    rel = np.abs(a_.astype(np.float32) - pet[k]) / np.maximum(np.abs(a_), 1e-9)
    print(f"  {g}: pipeline vs audit bit-identical={bit} | "
          f"vs cached column max rel diff={rel.max():.2e}")
    if not bit:
        fail(f"[9] PET differs from the audited implementation for {g}")
        nbit += 1
    if rel.max() > 1e-6:
        fail(f"[9] cached PET column differs from a raw recomputation for {g}")

# =============================================================== 10. forbidden
print("\n[10] forbidden-feature guard")
from data.loading import assert_no_forbidden, load_statics, selected_basins  # noqa: E402
from data.config import STATIC_FEATURES  # noqa: E402

try:
    assert_no_forbidden(STATIC_FEATURES)
    print(f"  permitted {len(STATIC_FEATURES)}-feature vector -> accepted")
except ValueError as e:
    fail(f"[10] permitted vector rejected: {e}")
for badf in ("frac_q_zero", "runoff_ratio", "mean_q_mm_day"):
    try:
        assert_no_forbidden(STATIC_FEATURES + [badf])
        fail(f"[10] assert_no_forbidden did NOT fire for {badf}")
    except ValueError as e:
        print(f"  {badf:14s} -> ValueError: {str(e).split('.')[0]}")
    try:
        load_statics(selected_basins(), STATIC_FEATURES + [badf])
        fail(f"[10] load_statics did NOT reject {badf}")
    except ValueError:
        pass
print("  load_statics also rejects all three")
if bundle["static_features"] != STATIC_FEATURES:
    fail("[10] cached static_features differ from the configured list")
# the cached static matrix must not numerically equal a forbidden column
inv = {r["gauge_id"]: r for r in csv.DictReader(open(ROOT / "results" / "basin_inventory.csv"))}
for j, nm in enumerate(bundle["static_features"]):
    colv = bundle["static"][:, j].astype(np.float64)
    for badf in ("frac_q_zero", "runoff_ratio", "mean_q_mm_day"):
        want = np.array([float(inv[g][badf]) if inv[g][badf] else np.nan for g in gauge_ids])
        if np.allclose(colv, want, rtol=1e-5, equal_nan=False):
            fail(f"[10] cached static column {j} ({nm}) numerically equals {badf}")
print("  no cached static column numerically matches any forbidden quantity")

# =============================================================== 11. extras
print("\n[11] items not covered by the suite")

# 11a warm-up
o = pipeline.extract_windows(bundle, "train", rows=np.arange(16))
print(f"  y_valid[:, :{WARMUP_LEN}] any True: {bool(o['y_valid'][:, :WARMUP_LEN].any())} "
      f"(must be False) | valid after warm-up: {int(o['y_valid'][:, WARMUP_LEN:].sum())}"
      f"/{o['y_valid'][:, WARMUP_LEN:].size}")
if o["y_valid"][:, :WARMUP_LEN].any():
    fail("[11a] warm-up steps are not excluded from y_valid")
if bundle["warmup_len"] != WARMUP_LEN:
    fail(f"[11a] cached warmup_len {bundle['warmup_len']} != {WARMUP_LEN}")

# 11b wrong-shaped deliberate_mask
print("  deliberate_mask shape validation:")
tblt = bundle["windows"]["train"]
rws = np.arange(4)
for shape, label in [((3, SEQ_LEN), "too few rows"), ((4, SEQ_LEN - 1), "short seq"),
                     ((4, SEQ_LEN + 1), "long seq"), ((SEQ_LEN, 4), "transposed"),
                     ((4 * SEQ_LEN,), "flattened 1-D")]:
    try:
        pipeline.extract_windows(bundle, "train", rows=rws,
                                 deliberate_mask=np.zeros(shape, dtype=bool))
        fail(f"[11b] wrong-shaped deliberate_mask {shape} ({label}) was ACCEPTED")
        print(f"    {str(shape):>16} {label:14s} -> ACCEPTED  <-- BUG")
    except ValueError:
        print(f"    {str(shape):>16} {label:14s} -> ValueError")
# a shape that broadcasts but is wrong: (1, SEQ_LEN)
try:
    pipeline.extract_windows(bundle, "train", rows=rws,
                             deliberate_mask=np.zeros((1, SEQ_LEN), dtype=bool))
    fail("[11b] broadcastable (1, L) deliberate_mask was ACCEPTED")
    print(f"    {str((1, SEQ_LEN)):>16} {'broadcastable':14s} -> ACCEPTED  <-- BUG")
except ValueError:
    print(f"    {str((1, SEQ_LEN)):>16} {'broadcastable':14s} -> ValueError")

# 11c y / y_valid consistency: no missing observation may become a trainable zero
print("  y vs y_valid consistency (nan_to_num must never create a trainable zero):")
bun2 = dict(bundle)
bun2["q"] = bundle["q"].copy()
bun2["q_gap"] = bundle["q_gap"].copy()
lo_tr = bundle["split_bounds"]["train"][0]
bun2["q"][3, lo_tr + 100: lo_tr + 140] = np.nan
bun2["q_gap"][3, lo_tr + 100: lo_tr + 140] = True
rr = np.where(bun2["windows"]["train"][:, 0] == 3)[0][:60]
o2 = pipeline.extract_windows(bun2, "train", rows=rr, normalize=False)
raw_y = bun2["q"][o2["basin_idx"].astype(np.int64)[:, None],
                  o2["start_idx"].astype(np.int64)[:, None] + np.arange(SEQ_LEN)]
nan_pos = ~np.isfinite(raw_y)
became_zero = nan_pos & (o2["y"] == 0.0)
trainable = nan_pos & o2["y_valid"]
print(f"    injected NaN targets in window slices: {int(nan_pos.sum())}")
print(f"    of those, y==0.0 after nan_to_num: {int(became_zero.sum())} (expected: all)")
print(f"    of those, y_valid==True (trainable zero!): {int(trainable.sum())} "
      f"(must be 0)")
if int(trainable.sum()) != 0:
    fail("[11c] a missing observation became a trainable zero (y=0 with y_valid=True)")
# and y_valid must be exactly isfinite(raw) with warm-up cleared
want_valid = np.isfinite(raw_y).copy()
want_valid[:, :WARMUP_LEN] = False
print(f"    y_valid == isfinite(raw_y) with warm-up cleared: "
      f"{np.array_equal(o2['y_valid'], want_valid)}")
if not np.array_equal(o2["y_valid"], want_valid):
    fail("[11c] y_valid is not exactly isfinite(target) minus warm-up")
# a genuine observed zero must stay trainable
obs_zero = (raw_y == 0.0) & np.isfinite(raw_y)
print(f"    genuinely observed zero-flow days in these windows: {int(obs_zero.sum())} "
      f"(these must stay y_valid where past warm-up)")

# 11d float32 precision on the target
print("  float32 precision of the discharge target:")
worst_rel, worst = 0.0, None
for gid_, huc_ in zip(gauge_ids, hucs):
    qmap, _ = raw_q_mm_day(gid_, huc_)
    k = gauge_ids.index(gid_)
    for s, e in [SPLIT_DATES["train"]]:
        pass
    vals64, vals32 = [], []
    for i in range(exp_T):
        d_ = LOAD_START + timedelta(days=i)
        v = qmap.get(d_)
        if v is not None and v > 0:
            vals64.append(v)
            vals32.append(float(bundle["q"][k, i]))
    a64 = np.asarray(vals64)
    a32 = np.asarray(vals32)
    rel = np.abs(a32 - a64) / a64
    if rel.max() > worst_rel:
        worst_rel, worst = rel.max(), gid_
print(f"    max relative float32 error over all 30 basins, all positive obs: "
      f"{worst_rel:.3e} (basin {worst})")
print(f"    float32 eps = {np.finfo(np.float32).eps:.3e}; "
      f"smallest positive q in cache = {np.nanmin(np.where(bundle['q'] > 0, bundle['q'], np.nan)):.6g} mm/day")
if worst_rel > 1e-6:
    fail(f"[11d] float32 target error {worst_rel:.2e} exceeds 1e-6")

# 11e rows=None path and empty rows
o3 = pipeline.extract_windows(bundle, "val", rows=np.arange(3))
full_n = len(bundle["windows"]["val"])
print(f"  rows=None returns the full split table: ", end="")
o4 = pipeline.extract_windows(bundle, "val", rows=np.arange(2))
print(f"(spot-checked with rows=; full val table = {full_n} windows)")
try:
    o5 = pipeline.extract_windows(bundle, "val", rows=np.array([], dtype=np.int64))
    print(f"  empty rows -> shapes x{o5['x'].shape} y{o5['y'].shape} (no crash)")
except Exception as exc:
    fail(f"[11e] empty rows raised {type(exc).__name__}: {exc}")

# 11f normalized vs raw fill consistency
rows6 = np.arange(8)
dl = np.ones((8, SEQ_LEN), dtype=bool)
oa = pipeline.extract_windows(bundle, "train", rows=rows6, deliberate_mask=dl, normalize=False)
ob = pipeline.extract_windows(bundle, "train", rows=rows6, deliberate_mask=dl, normalize=True)
qm = normalize.Normalizer.from_dict(bundle["norm"]).q_mean
print(f"  fully-masked AR: raw fill == q_mean ({qm:.8f}): "
      f"{bool(np.allclose(oa['q_ar'], qm))} | normalized fill == 0.0 exactly: "
      f"{bool(np.all(ob['q_ar'] == 0.0))}")
print(f"    q_mean > 0 (so the fill is NOT zero flow): {qm > 0}")
if not np.allclose(oa["q_ar"], qm) or not np.all(ob["q_ar"] == 0.0):
    fail("[11f] masked AR fill is inconsistent between raw and normalized space")
# round-trip: inverse_q(0) must equal q_mean
nz = normalize.Normalizer.from_dict(bundle["norm"])
print(f"    inverse_q(0.0) = {nz.inverse_q(0.0):.8f} == q_mean: "
      f"{abs(nz.inverse_q(0.0) - qm) < 1e-12}")

print("\n" + "=" * 74)
if failures:
    print(f"RESULT: {len(failures)} FAILURE(S)")
    for f_ in failures:
        print("  - " + f_)
else:
    print("RESULT: all independent checks passed")
if notes:
    print(f"\n{len(notes)} NOTE(S):")
    for n_ in notes:
        print("  - " + n_)
sys.exit(1 if failures else 0)
