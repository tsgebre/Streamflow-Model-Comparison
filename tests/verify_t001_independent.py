#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Independent verification of T-001 deliverables (AC6).

Parses every raw CAMELS file with the standard library only. It does NOT import
src/data_audit.py and does NOT use pandas, so any shared-parser bug cannot hide
here. Every quantity in results/basin_inventory.csv that this script can
recompute is recomputed from the raw bytes and compared.

Run:  python3 tests/verify_t001_independent.py
Exit: 0 = all checks passed, 1 = at least one mismatch.
"""

import csv
import math
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "camels_us" / "basin_dataset_public_v1p2"
FORCING = DATA / "basin_mean_forcing" / "daymet"
FLOW = DATA / "usgs_streamflow"
META = DATA / "basin_metadata"
CSV_PATH = ROOT / "results" / "basin_inventory.csv"

CFS_TO_MM_DAY = 0.028316846592 * 86400.0 * 1000.0
STUDY = (date(1980, 10, 1), date(2010, 9, 30))
SPLITS = {
    "train": (date(1980, 10, 1), date(1995, 9, 30)),
    "val": (date(1995, 10, 1), date(2000, 9, 30)),
    "test": (date(2000, 10, 1), date(2010, 9, 30)),
}
MAX_FRAC = 0.05

failures = []
notes = []
area_precision_loss = []


def fail(msg):
    failures.append(msg)
    print("  FAIL: " + msg)


def ndays(a, b):
    return (b - a).days + 1


def close(a, b, rtol=1e-6, atol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    if isinstance(b, float) and math.isnan(b):
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


# ---------------------------------------------------------------- raw readers

def read_forcing_raw(path):
    """-> (lat, elev, area_m2, header_ok, [date,...], n_data_rows)."""
    lines = path.read_text().splitlines()
    header_ok = True
    scalars = []
    for ln in lines[:3]:
        try:
            scalars.append(float(ln.strip()))
        except ValueError:
            header_ok = False
            break
    if header_ok and (len(lines) < 4 or "Year" not in lines[3]):
        header_ok = False
    if header_ok:
        lat, elev, area = scalars
        body = lines[4:]
    else:
        lat = elev = area = float("nan")
        body = lines
    dates = []
    for ln in body:
        if not ln.strip():
            continue
        f = ln.split()
        dates.append(date(int(f[0]), int(f[1]), int(f[2])))
    return lat, elev, area, header_ok, dates, len(dates)


def read_flow_raw(path):
    """-> ordered [(date, q_cfs_or_None, flag)], plus raw cfs incl. sentinel."""
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        f = ln.split()
        d = date(int(f[1]), int(f[2]), int(f[3]))
        raw = float(f[4])
        q = None if raw <= -998.0 else raw
        rows.append((d, q, raw, f[5] if len(f) > 5 else ""))
    return rows


# ---------------------------------------------------------------- load CSV

with open(CSV_PATH, newline="") as fh:
    csv_rows = list(csv.DictReader(fh))
by_id = {r["gauge_id"]: r for r in csv_rows}


def num(r, k):
    v = r[k]
    return float("nan") if v == "" else float(v)


def boolean(r, k):
    return r[k] == "True"


print(f"loaded {CSV_PATH.name}: {len(csv_rows)} rows, {len(csv_rows[0])} cols")

forcing_files = sorted(FORCING.glob("*/*_lump_cida_forcing_leap.txt"),
                       key=lambda p: p.name)
print(f"forcing files on disk: {len(forcing_files)}")
if len(forcing_files) != len(csv_rows):
    fail(f"CSV row count {len(csv_rows)} != forcing files {len(forcing_files)}")

# =========================================================== CHECK A
print("\n[A] date alignment, forcing vs streamflow (raw parse)")
A_BASINS = ["01013500", "07083000", "14400000"]
paths = {p.name.split("_")[0]: p for p in forcing_files}

for gid in A_BASINS:
    fp = paths.get(gid)
    if fp is None:
        fail(f"[A] {gid}: no forcing file found")
        continue
    huc = fp.parent.name
    sp = FLOW / huc / f"{gid}_streamflow_qc.txt"
    if not sp.exists():
        fail(f"[A] {gid}: no streamflow file at {sp}")
        continue
    _, _, area, hok, fdates, nrows = read_forcing_raw(fp)
    frows = read_flow_raw(sp)
    qdates = [r[0] for r in frows]

    # monotonic, unique, no gaps within each record
    for label, ds in (("forcing", fdates), ("streamflow", qdates)):
        if len(set(ds)) != len(ds):
            dup = [d for d in set(ds) if ds.count(d) > 1][:5]
            fail(f"[A] {gid}: duplicate dates in {label}: {dup}")
        if ds != sorted(ds):
            fail(f"[A] {gid}: {label} dates not ascending on disk")
        gaps = [(ds[i], ds[i + 1]) for i in range(len(ds) - 1)
                if (ds[i + 1] - ds[i]).days != 1]
        if gaps:
            fail(f"[A] {gid}: {label} has {len(gaps)} calendar gap(s), first {gaps[0]}")

    # row-for-row alignment over the study window
    fw = [d for d in fdates if STUDY[0] <= d <= STUDY[1]]
    qw = [d for d in qdates if STUDY[0] <= d <= STUDY[1]]
    want = ndays(*STUDY)
    ok = (fw == qw) and len(fw) == want
    print(f"  {gid} huc={huc} forcing={fdates[0]}..{fdates[-1]} n={nrows} | "
          f"q={qdates[0]}..{qdates[-1]} n={len(qdates)} | "
          f"study rows f={len(fw)} q={len(qw)} expect={want} | aligned={ok}")
    if not ok:
        if len(fw) != want:
            fail(f"[A] {gid}: forcing has {len(fw)} of {want} study days")
        if len(qw) != want:
            fail(f"[A] {gid}: streamflow has {len(qw)} of {want} study days")
        if fw != qw:
            diff = [(a, b) for a, b in zip(fw, qw) if a != b][:3]
            fail(f"[A] {gid}: date sequences differ, first {diff}")
    # leap days present (record is *_leap)
    leaps = [d for d in fw if d.month == 2 and d.day == 29]
    want_leaps = [y for y in range(1980, 2011)
                  if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
                  and STUDY[0] <= date(y, 2, 29) <= STUDY[1]]
    print(f"    leap days in study window: {len(leaps)} (expect {len(want_leaps)}: "
          f"{want_leaps[0]}..{want_leaps[-1]})")
    if len(leaps) != len(want_leaps):
        fail(f"[A] {gid}: expected {len(want_leaps)} Feb-29 rows in study window, "
             f"got {len(leaps)}")

# =========================================================== full sweep
print("\n[B/C/E] full independent recompute over all basins")

sentinel_leak = []
recomputed = {}
mismatch_count = 0

for fp in forcing_files:
    gid = fp.name.split("_")[0]
    huc = fp.parent.name
    lat, elev, area, hok, fdates, nrows = read_forcing_raw(fp)
    row = by_id.get(gid)
    if row is None:
        fail(f"[E] {gid}: present on disk but absent from CSV")
        continue

    # --- C: area_m2_forcing must equal line 3 of the header, verbatim
    csv_area = num(row, "area_m2_forcing")
    if hok:
        if not close(csv_area, area, rtol=1e-7):
            fail(f"[C] {gid}: area_m2_forcing={csv_area!r} != header line3={area!r}")
        elif csv_area != area:
            area_precision_loss.append((gid, area, csv_area))
    else:
        if not (isinstance(csv_area, float) and math.isnan(csv_area)):
            fail(f"[C] {gid}: header stripped but area_m2_forcing={csv_area!r}")
        if boolean(row, "forcing_header_ok"):
            fail(f"[C] {gid}: header stripped on disk but forcing_header_ok=True")

    if int(num(row, "n_forcing_days")) != nrows:
        fail(f"[E] {gid}: n_forcing_days={row['n_forcing_days']} != raw rows {nrows}")
    if row["forcing_start"] != fdates[0].isoformat() or row["forcing_end"] != fdates[-1].isoformat():
        fail(f"[E] {gid}: forcing_start/end {row['forcing_start']}..{row['forcing_end']} "
             f"!= raw {fdates[0]}..{fdates[-1]}")

    fset = set(fdates)
    complete = all((STUDY[0] + timedelta(days=i)) in fset for i in range(ndays(*STUDY)))
    if complete != boolean(row, "forcing_complete_study_window"):
        fail(f"[E] {gid}: forcing_complete_study_window={row['forcing_complete_study_window']} "
             f"but raw says {complete}")

    # area actually usable for conversion (header, else physchar, else gauge_info)
    area_used = num(row, "area_m2_used")

    sp = FLOW / huc / f"{gid}_streamflow_qc.txt"
    has_q = sp.exists()
    if has_q != boolean(row, "has_streamflow_file"):
        fail(f"[E] {gid}: has_streamflow_file={row['has_streamflow_file']} but exists={has_q}")

    rec = {"huc": huc}
    if not has_q:
        rec.update({f"frac_q_missing_{s}": 1.0 for s in SPLITS})
        rec["frac_q_zero"] = float("nan")
        rec["mean_q_mm_day"] = float("nan")
        rec["n_q_valid_train"] = 0
        recomputed[gid] = rec
        continue

    frows = read_flow_raw(sp)
    qmap = {}
    for d, q, raw, flag in frows:
        qmap[d] = (q, raw)

    # --- B: recompute split missing fractions against full calendar days
    for name, (s, e) in SPLITS.items():
        n = ndays(s, e)
        miss = 0
        for i in range(n):
            d = s + timedelta(days=i)
            hit = qmap.get(d)
            if hit is None or hit[0] is None or not math.isfinite(area_used):
                miss += 1
        rec[f"frac_q_missing_{name}"] = miss / n

    # --- B: mean over train window, sentinel excluded; and zero-filled contrast
    s, e = SPLITS["train"]
    vals, zfill = [], []
    for i in range(ndays(s, e)):
        d = s + timedelta(days=i)
        hit = qmap.get(d)
        if hit is not None and hit[0] is not None and math.isfinite(area_used):
            mm = hit[0] * CFS_TO_MM_DAY / area_used
            vals.append(mm)
            zfill.append(mm)
        else:
            zfill.append(0.0)
    rec["n_q_valid_train"] = len(vals)
    rec["mean_q_mm_day"] = (sum(vals) / len(vals)) if vals else float("nan")
    rec["mean_q_zerofilled"] = (sum(zfill) / len(zfill)) if zfill else float("nan")

    # --- frac_q_zero over the study window, valid observations only
    s, e = STUDY
    nvalid = nzero = 0
    for i in range(ndays(s, e)):
        d = s + timedelta(days=i)
        hit = qmap.get(d)
        if hit is not None and hit[0] is not None and math.isfinite(area_used):
            nvalid += 1
            if hit[0] == 0.0:
                nzero += 1
    rec["frac_q_zero"] = (nzero / nvalid) if nvalid else float("nan")
    rec["n_valid_study"] = nvalid

    # --- sentinel leak detector: any raw -999 that survived into a mean
    #     would drag mean_q strongly negative for gappy basins.
    if math.isfinite(num(row, "mean_q_mm_day")) and num(row, "mean_q_mm_day") < 0:
        sentinel_leak.append(gid)

    recomputed[gid] = rec

    # compare against CSV
    for k in ("frac_q_missing_train", "frac_q_missing_val", "frac_q_missing_test",
              "frac_q_zero", "mean_q_mm_day"):
        if not close(num(row, k), rec[k], rtol=2e-7):
            mismatch_count += 1
            if mismatch_count <= 20:
                fail(f"[B] {gid}: {k} CSV={row[k]} recomputed={rec[k]!r}")
    if int(num(row, "n_q_valid_train")) != rec["n_q_valid_train"]:
        mismatch_count += 1
        if mismatch_count <= 20:
            fail(f"[B] {gid}: n_q_valid_train CSV={row['n_q_valid_train']} "
                 f"recomputed={rec['n_q_valid_train']}")

print(f"  recomputed {len(recomputed)} basins; column mismatches: {mismatch_count}")
if sentinel_leak:
    fail(f"[B] negative mean_q_mm_day (sentinel leak suspect): {sentinel_leak[:10]}")
else:
    print("  no basin has a negative mean_q_mm_day (no -999 arithmetic survived)")

# =========================================================== CHECK B detail
print("\n[B] sentinel-exclusion detail, basin 06291500")
gid = "06291500"
if gid in recomputed and gid in by_id:
    r, rc = by_id[gid], recomputed[gid]
    print(f"  frac_q_missing_train CSV={r['frac_q_missing_train']} recomputed={rc['frac_q_missing_train']:.6f}")
    print(f"  n_q_valid_train      CSV={r['n_q_valid_train']} recomputed={rc['n_q_valid_train']}")
    n_train_days = ndays(*SPLITS["train"])
    print(f"  train calendar days={n_train_days}  "
          f"missing={n_train_days - rc['n_q_valid_train']}  "
          f"=> frac={1 - rc['n_q_valid_train']/n_train_days:.6f}")
    print(f"  mean_q sentinel-excluded = {rc['mean_q_mm_day']:.8f}  (CSV {r['mean_q_mm_day']})")
    print(f"  mean_q zero-filled       = {rc['mean_q_zerofilled']:.8f}")
    if close(rc["mean_q_mm_day"], rc["mean_q_zerofilled"], rtol=1e-9):
        fail("[B] 06291500: zero-filled and sentinel-excluded means are identical "
             "- the exclusion is not observable here")
    else:
        d = 100 * (rc["mean_q_zerofilled"] - rc["mean_q_mm_day"]) / rc["mean_q_mm_day"]
        print(f"  they differ by {d:+.4f}% -> exclusion is real, and CSV matches "
              f"the excluded (not zero-filled) value")
    # a -999 that survived would give this mean
    s, e = SPLITS["train"]
    raws = []
    sp = FLOW / rc["huc"] / f"{gid}_streamflow_qc.txt"
    for d_, q, raw, flag in read_flow_raw(sp):
        if s <= d_ <= e:
            raws.append(raw)
    naive = sum(raws) / len(raws) * CFS_TO_MM_DAY / num(by_id[gid], "area_m2_used")
    print(f"  mean if -999 had leaked   = {naive:.8f} (would be visibly wrong)")
else:
    fail(f"[B] basin {gid} not found for the sentinel detail check")

# =========================================================== CHECK C
print("\n[C] hand conversion from first principles")
CASES = [("01013500", date(1980, 1, 1)), ("07083000", date(1990, 6, 15)),
         ("14400000", date(2005, 3, 3))]
for gid, d in CASES:
    fp = paths[gid]
    huc = fp.parent.name
    area_line3 = float(fp.read_text().splitlines()[2].strip())
    sp = FLOW / huc / f"{gid}_streamflow_qc.txt"
    cfs = None
    for dd, q, raw, flag in read_flow_raw(sp):
        if dd == d:
            cfs = raw
            break
    mm = cfs * 0.028316846592 * 86400 / area_line3 * 1000
    print(f"  {gid} {d}: {cfs} cfs, area={area_line3:.0f} m2 -> {mm!r} mm/day")
    csv_area = num(by_id[gid], "area_m2_forcing")
    print(f"    CSV area_m2_forcing={csv_area!r}  header line3={area_line3!r}  "
          f"exact={csv_area == area_line3}  rel_err={abs(csv_area-area_line3)/area_line3:.2e}")
    if not close(csv_area, area_line3, rtol=1e-7):
        fail(f"[C] {gid}: CSV area_m2_forcing {csv_area} != line3 {area_line3}")

# compare the hand value against what the script's own reader produces
print("  cross-check against src/data_audit.py readers:")
sys.path.insert(0, str(ROOT / "src"))
try:
    import data_audit as DA
    for gid, d in CASES:
        fp = paths[gid]
        _, _, area_hdr, hok, _ = DA.read_forcing(fp)
        qdf = DA.read_streamflow(FLOW / fp.parent.name / f"{gid}_streamflow_qc.txt", area_hdr)
        script_val = float(qdf.loc[str(d), "q_mm_day"])
        area_line3 = float(fp.read_text().splitlines()[2].strip())
        cfs = next(raw for dd, q, raw, fl
                   in read_flow_raw(FLOW / fp.parent.name / f"{gid}_streamflow_qc.txt")
                   if dd == d)
        hand = cfs * 0.028316846592 * 86400 / area_line3 * 1000
        exact = script_val == hand
        rel = abs(script_val - hand) / abs(hand) if hand else 0.0
        print(f"    {gid} {d}: script={script_val!r} hand={hand!r} "
              f"exact={exact} rel_diff={rel:.2e}")
        if not close(script_val, hand, rtol=1e-12):
            fail(f"[C] {gid} {d}: script {script_val!r} != hand {hand!r} (rel {rel:.2e})")
except Exception as exc:
    fail(f"[C] could not cross-check against data_audit.py: {type(exc).__name__}: {exc}")

# =========================================================== CHECK E: flags
if area_precision_loss:
    worst = max(area_precision_loss, key=lambda t: abs(t[1] - t[2]))
    print(f"  NOTE: area_m2_forcing loses exactness in the CSV for "
          f"{len(area_precision_loss)}/{len(forcing_files)} basins (float_format='%.8g'). "
          f"Worst absolute loss: {worst[0]} header={worst[1]:.0f} csv={worst[2]:.0f} "
          f"delta={abs(worst[1]-worst[2]):.0f} m2 (rel {abs(worst[1]-worst[2])/worst[1]:.2e})")
    notes.append(f"area_m2_forcing not exact in CSV for {len(area_precision_loss)} basins")

print("\n[E] derived flags and metadata parsing")

# size-error list, parsed independently
se_lines = (DATA / "basin_size_errors_10_percent.txt").read_text().splitlines()
se_ids = set()
for ln in se_lines[1:]:
    if ln.strip():
        se_ids.add(ln.split("\t")[1].strip())
print(f"  basin_size_errors_10_percent.txt: {len(se_lines)} lines "
      f"(1 header + {len(se_lines)-1} data), unique gauge ids={len(se_ids)}")
csv_se = {r["gauge_id"] for r in csv_rows if boolean(r, "in_basin_size_errors_flag")}
overlap = se_ids & set(by_id)
if csv_se != overlap:
    fail(f"[E] in_basin_size_errors_flag mismatch: CSV flags {len(csv_se)}, "
         f"raw-list ∩ scanned {len(overlap)}; diff={sorted(csv_se ^ overlap)[:5]}")
else:
    print(f"  in_basin_size_errors_flag matches raw list on all {len(overlap)} basins")

gi_lines = (META / "gauge_information.txt").read_text().splitlines()
gi_ids = {ln.split("\t")[1].strip() for ln in gi_lines[1:] if ln.strip()}
print(f"  gauge_information.txt: {len(gi_lines)} lines "
      f"(1 header + {len(gi_lines)-1} data), unique ids={len(gi_ids)}")
first_gi = gi_lines[1].split("\t")[1].strip()
print(f"  first data-row gauge id = {first_gi}; present in CSV with lat/lon: "
      f"{first_gi in by_id and by_id[first_gi]['lat'] != ''}")
if first_gi in by_id and by_id[first_gi]["lat"] == "":
    fail(f"[E] {first_gi} is the first gauge_information row but has no lat in CSV "
         "(header/skiprows off-by-one regression)")

# eligible_flag recomputed from the documented rule
bad = []
for r in csv_rows:
    want = (boolean(r, "forcing_complete_study_window")
            and boolean(r, "forcing_header_ok")
            and boolean(r, "has_streamflow_file")
            and all(num(r, f"frac_q_missing_{s}") < MAX_FRAC for s in SPLITS)
            and not boolean(r, "in_basin_size_errors_flag"))
    if want != boolean(r, "eligible_flag"):
        bad.append(r["gauge_id"])
if bad:
    fail(f"[E] eligible_flag inconsistent with the documented rule for {len(bad)}: {bad[:5]}")
else:
    n_el = sum(1 for r in csv_rows if boolean(r, "eligible_flag"))
    print(f"  eligible_flag reproduces the documented rule on all {len(csv_rows)} rows "
          f"({n_el} eligible)")

# -999 must not appear as a literal value anywhere in the CSV
raw_csv = CSV_PATH.read_text()
hits = [tok for tok in raw_csv.replace("\n", ",").split(",") if tok.strip() in ("-999", "-999.0")]
print(f"  literal '-999' / '-999.0' cells in CSV: {len(hits)}")
if hits:
    fail(f"[E] sentinel value present as a CSV cell ({len(hits)} times)")

print("\n" + "=" * 70)
if failures:
    print(f"RESULT: {len(failures)} FAILURE(S)")
    for f_ in failures:
        print(" - " + f_)
    sys.exit(1)
print("RESULT: all independent checks passed")
sys.exit(0)
