#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Independent verification of T-005 (AC3).

Adversarial where it matters: rather than re-running the implementer's assertions,
this constructs mis-wirings and asks whether the stated probe would catch them,
and re-derives model expectations from the raw CAMELS text where practical.

Run:  python3 tests/verify_t005_independent.py
Exit: 0 = all checks passed, 1 = at least one failure.
"""

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "camels_us" / "basin_dataset_public_v1p2"
FORCING = DATA / "basin_mean_forcing" / "daymet"
FLOW = DATA / "usgs_streamflow"
CFS = 0.028316846592 * 86400.0 * 1000.0
TRAIN = (date(1980, 10, 1), date(1995, 9, 30))

failures, notes = [], []


def fail(m):
    failures.append(m)
    print("  FAIL: " + m)


def note(m):
    notes.append(m)
    print("  NOTE: " + m)


import losses  # noqa: E402
from data import pipeline  # noqa: E402
from data.masking import make_mask  # noqa: E402
from models import climatology, lstm, persistence  # noqa: E402
from models.augment import sample_augmentation  # noqa: E402

torch.use_deterministic_algorithms(True)

bundle = pipeline.load()
gids, hucs = list(bundle["gauge_ids"]), list(bundle["hucs"])
dates = bundle["dates"]
rows = np.arange(0, 24)
nb = pipeline.extract_windows(bundle, "train", rows=rows)
batch = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
         for k, v in nb.items()}


def T(k):
    return batch[k].float() if batch[k].dtype != torch.bool else batch[k]


def raw_q(gid, huc):
    fp = FORCING / huc / f"{gid}_lump_cida_forcing_leap.txt"
    area = float(fp.read_text().splitlines()[2].strip())
    out = {}
    for ln in (FLOW / huc / f"{gid}_streamflow_qc.txt").read_text().splitlines():
        f = ln.split()
        if f:
            c = float(f[4])
            out[date(int(f[1]), int(f[2]), int(f[3]))] = None if c <= -998.0 else c * CFS / area
    return out


print("=" * 76)
print("T-005 INDEPENDENT VERIFICATION")
print("=" * 76)

# ============================================================ 1. lstm_f
print("\n[1] lstm_f AR invariance — and whether the probe can be fooled")


def probe(model, b=batch, vary_mask=False):
    """The implementer's probe: outputs bit-identical under arbitrary AR."""
    base = model(T("x"), T("s")).detach()
    n, L = b["q_ar"].shape
    cases = [("zeros", torch.zeros(n, L)), ("huge", torch.full((n, L), 1e9)),
             ("negative", torch.full((n, L), -1e9)),
             ("nan", torch.full((n, L), float("nan"))),
             ("posinf", torch.full((n, L), float("inf"))),
             ("neginf", torch.full((n, L), float("-inf"))),
             ("noise", torch.randn(n, L) * 100.0), ("the_target", b["y"].float())]
    for _, ar in cases:
        mf = b["mask_flag"]
        if vary_mask:
            mf = torch.ones_like(mf)
        got = model(T("x"), T("s"), ar, mf).detach()
        if not torch.equal(base, got):
            return False
    return True


m = lstm.build("lstm_f", seed=0).eval()
print(f"  real lstm_f: input_size={m.config.input_size} "
      f"(8 dynamic + 10 static = 18), params={lstm.param_count(m)}")
if m.config.input_size != 18:
    fail("[1] lstm_f input_size != 18")
print(f"  probe on the real lstm_f -> {probe(m)}")
if not probe(m):
    fail("[1] real lstm_f fails its own invariance probe")

# structural check: no gradient path from q_ar
ar = torch.zeros_like(T("q_ar")).requires_grad_(True)
out = m(T("x"), T("s"), ar, batch["mask_flag"])
out.sum().backward()
print(f"  d(output)/d(q_ar): {'None (no graph path)' if ar.grad is None else ar.grad.abs().max().item()}")
if ar.grad is not None and ar.grad.abs().max().item() != 0.0:
    fail("[1] gradient flows from q_ar into lstm_f output")

print("\n  Constructing mis-wirings the probe has NOT been shown to catch:")


class M_TrainOnly(lstm.StreamflowLSTM):
    """Leak active only in train() mode."""

    def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
        b, L, _ = x.shape
        base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
        if self.training and q_ar is not None:
            base = base.clone()
            base[..., 0] = base[..., 0] + q_ar
        return base


class M_MaskFlag(lstm.StreamflowLSTM):
    """Leaks mask_flag (not q_ar) — lstm_f learns which days were withheld."""

    def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
        b, L, _ = x.shape
        base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
        if mask_flag is not None:
            base = base.clone()
            base[..., 0] = base[..., 0] + mask_flag.to(x.dtype)
        return base


class M_DormantAtInit(lstm.StreamflowLSTM):
    """AR wired through a head initialised to exactly zero: invariant until trained."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        self.ar_head = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(self.ar_head.weight)

    def forward(self, x, s, q_ar=None, mask_flag=None):
        base = super().forward(x, s, q_ar, mask_flag)
        if q_ar is None:
            return base
        return base + self.ar_head(torch.nan_to_num(q_ar).unsqueeze(-1)).squeeze(-1)


class M_Tiny(lstm.StreamflowLSTM):
    """Leak scaled by 1e-12 — would survive an allclose-based probe."""

    def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
        b, L, _ = x.shape
        base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
        if q_ar is not None:
            base = base.clone()
            base[..., 0] = base[..., 0] + torch.nan_to_num(q_ar) * 1e-12
        return base


cfg = lstm.CONFIGS["lstm_f"]
results = []
for cls, label, desc in [
    (M_TrainOnly, "train-mode-only leak", "leak gated on self.training"),
    (M_MaskFlag, "mask_flag leak", "leaks mask_flag, not q_ar"),
    (M_DormantAtInit, "dormant-at-init leak", "AR head zero-initialised"),
    (M_Tiny, "1e-12 magnitude leak", "leak below allclose tolerance"),
]:
    torch.manual_seed(0)
    mm = cls(cfg).eval()
    caught = not probe(mm)
    results.append((label, desc, caught))
    print(f"    {label:24s} ({desc:32s}) -> probe {'CATCHES' if caught else 'PASSES  <-- MISSED'}")

# demonstrate that the missed ones are genuine leaks
print("\n  Are the missed ones genuine leaks? (does AR/mask actually change behaviour)")
torch.manual_seed(0)
mt = M_TrainOnly(cfg).train()
a = mt(T("x"), T("s"), torch.zeros_like(T("q_ar")), batch["mask_flag"]).detach()
b_ = mt(T("x"), T("s"), torch.full_like(T("q_ar"), 50.0), batch["mask_flag"]).detach()
print(f"    train-mode-only: in .train() mode output changes with AR: "
      f"{not torch.equal(a, b_)} (max delta {(a-b_).abs().max():.4g})")

torch.manual_seed(0)
mk = M_MaskFlag(cfg).eval()
a = mk(T("x"), T("s"), T("q_ar"), torch.zeros_like(batch["mask_flag"])).detach()
b_ = mk(T("x"), T("s"), T("q_ar"), torch.ones_like(batch["mask_flag"])).detach()
print(f"    mask_flag leak : output changes with mask_flag (p=0 vs p=1): "
      f"{not torch.equal(a, b_)} (max delta {(a-b_).abs().max():.4g})")

torch.manual_seed(0)
md = M_DormantAtInit(cfg)
opt = torch.optim.Adam(md.parameters(), lr=1e-2)
bv = torch.from_numpy(losses.basin_train_variance(bundle))[batch["basin_idx"].long()]
for _ in range(30):
    opt.zero_grad()
    yh = md(T("x"), T("s"), T("q_ar"), batch["mask_flag"])
    losses.nse_loss(yh, T("y"), batch["y_valid"], bv).backward()
    opt.step()
md.eval()
a = md(T("x"), T("s"), torch.zeros_like(T("q_ar")), batch["mask_flag"]).detach()
b_ = md(T("x"), T("s"), torch.full_like(T("q_ar"), 50.0), batch["mask_flag"]).detach()
print(f"    dormant-at-init: after 30 training steps, output changes with AR: "
      f"{not torch.equal(a, b_)} (max delta {(a-b_).abs().max():.4g}); "
      f"ar_head weight {md.ar_head.weight.item():.4g}")

for label, desc, caught in results:
    if not caught:
        note(f"lstm_f probe MISSES the '{label}' mis-wiring ({desc})")

# ============================================================ 2. variance guard
print("\n[2] near-zero-variance guard, both directions")
from data import normalize as nz  # noqa: E402
from data.config import DYNAMIC_FEATURES, MIN_FEATURE_SD, STATIC_FEATURES  # noqa: E402

lo, hi = bundle["split_bounds"]["train"]
print(f"  MIN_FEATURE_SD = {MIN_FEATURE_SD:g}; dynamic features = {DYNAMIC_FEATURES}")
try:
    nz.fit(bundle["dynamic"], bundle["q"], bundle["static"], lo, hi,
           DYNAMIC_FEATURES, STATIC_FEATURES)
    print("  real 8-feature cache -> accepted")
except ValueError as e:
    fail(f"[2] real cache rejected: {e}")

for kind, mutate in (("dynamic", "d"), ("static", "s"), ("target", "q")):
    d, q, s = bundle["dynamic"].copy(), bundle["q"].copy(), bundle["static"].copy()
    if mutate == "d":
        d[:, :, 0] = 3.0
    elif mutate == "s":
        s[:, 2] = 1.0
    else:
        q[:, lo:hi + 1] = 2.5
    try:
        nz.fit(d, q, s, lo, hi, DYNAMIC_FEATURES, STATIC_FEATURES)
        fail(f"[2] constant {kind} feature was ACCEPTED")
    except ValueError as e:
        print(f"  constant {kind:8s} -> ValueError: {str(e).split('.')[0]}")

# boundary: SD just below / just above the threshold
print(f"  boundary behaviour around SD = {MIN_FEATURE_SD:g}:")
n_tr = hi - lo + 1
for factor, expect in ((0.5, "reject"), (2.0, "accept")):
    d = bundle["dynamic"].copy()
    target_sd = MIN_FEATURE_SD * factor
    col = np.zeros((d.shape[0], d.shape[1]), dtype=np.float64)
    col[:, lo:hi + 1] = np.tile(
        np.array([-target_sd, target_sd] * (n_tr // 2 + 1))[:n_tr], (d.shape[0], 1))
    d[:, :, 0] = col.astype(np.float32)
    got_sd = d[:, lo:hi + 1, 0].astype(np.float64).std()
    try:
        nz.fit(d, bundle["q"], bundle["static"], lo, hi, DYNAMIC_FEATURES, STATIC_FEATURES)
        res = "accept"
    except ValueError:
        res = "reject"
    print(f"    SD={got_sd:.3g} ({factor}x threshold) -> {res} (expected {expect})")
    if res != expect:
        fail(f"[2] SD={got_sd:.3g} -> {res}, expected {expect}")

# ============================================================ 3. persistence
print("\n[3] persistence against raw-file expectations")
means = persistence.train_basin_means(bundle)
# independent train mean from raw files, for 3 basins
for k in (0, 6, 29):
    qm = raw_q(gids[k], hucs[k])
    v = [qm[TRAIN[0] + timedelta(days=i)] for i in range(374)
         if qm.get(TRAIN[0] + timedelta(days=i)) is not None]
    v = [qm[TRAIN[0] + timedelta(days=i)] for i in range((TRAIN[1] - TRAIN[0]).days + 1)
         if qm.get(TRAIN[0] + timedelta(days=i)) is not None]
    hand = float(np.mean(v))
    rel = abs(hand - float(means[k])) / hand
    print(f"  {gids[k]}: raw train mean={hand:.8f}  model={float(means[k]):.8f}  rel={rel:.2e}")
    if rel > 2e-6:
        fail(f"[3] {gids[k]} train mean mismatch")

tbl = bundle["windows"]["test"]
sel = np.arange(0, len(tbl), len(tbl) // 40)[:40]
o = pipeline.extract_windows(bundle, "test", rows=sel, normalize=False)
for p in (0.0, 0.3, 0.7, 1.0):
    dm = make_mask("iid", len(sel), p, seed=1000)
    o2 = pipeline.extract_windows(bundle, "test", rows=sel, deliberate_mask=dm,
                                  normalize=False)
    pred = persistence.predict(o["q_ar"], o2["mask_flag"], means, o["basin_idx"])
    # hand carry-forward, pure python
    hand = np.empty_like(pred)
    for i in range(pred.shape[0]):
        cur = float(means[o["basin_idx"][i]])
        for t in range(pred.shape[1]):
            if not o2["mask_flag"][i, t]:
                cur = float(o["q_ar"][i, t])
            hand[i, t] = cur
    agree = np.array_equal(pred, hand)
    const = np.allclose(pred, means[o["basin_idx"]][:, None]) if p == 1.0 else None
    print(f"  p={p}: masked frac={o2['mask_flag'].mean():.4f} | matches hand "
          f"carry-forward: {agree}" + (f" | equals basin mean everywhere: {const}"
                                       if p == 1.0 else ""))
    if not agree:
        fail(f"[3] persistence disagrees with hand carry-forward at p={p}")
    if p == 1.0 and not const:
        fail("[3] persistence at p=1.0 is not the per-basin train mean")

# the real gap basin 02137727
gi = gids.index("02137727")
tr_lo = bundle["split_bounds"]["train"][0]
rr = np.where(bundle["windows"]["train"][:, 0] == gi)[0][:1]
og = pipeline.extract_windows(bundle, "train", rows=rr, normalize=False)
pg = persistence.predict(og["q_ar"], og["mask_flag"], means, og["basin_idx"])
print(f"  02137727 first train window: gap_ar[0]={bool(og['gap_ar'][0,0])}, "
      f"prediction[0]={pg[0,0]:.6f}, basin train mean={means[gi]:.6f}, "
      f"fallback used: {abs(pg[0,0]-means[gi])<1e-6}")
if not (og["gap_ar"][0, 0] and abs(pg[0, 0] - means[gi]) < 1e-6):
    fail("[3] real gap at position 0 did not fall back to the basin train mean")

# ============================================================ 4. climatology
print("\n[4] climatology: train-only, DOY folding, +/-5-day window")
table = climatology.fit(bundle)
print(f"  table shape {table.shape} (expect (30, 365))")
if table.shape != (30, 365):
    fail("[4] climatology table shape wrong")

# corrupt val+test
bad = dict(bundle)
bad["q"] = bundle["q"].copy()
bad["q"][:, hi + 1:] = 1e6
t2 = climatology.fit(bad)
print(f"  set all val+test discharge to 1e6 -> table unchanged: "
      f"{np.array_equal(table, t2)}")
if not np.array_equal(table, t2):
    fail("[4] climatology depends on val/test data")

# independent recompute for one basin from RAW text
k = 0
qm = raw_q(gids[k], hucs[k])
tot = np.zeros(365)
cnt = np.zeros(365)
d = TRAIN[0]
while d <= TRAIN[1]:
    v = qm.get(d)
    if v is not None:
        doy = (d - date(d.year, 1, 1)).days  # 0-based
        leap = (d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0))
        if leap and doy >= 59:
            doy -= 1
        tot[doy] += v
        cnt[doy] += 1
    d += timedelta(days=1)
idx = (np.arange(365)[:, None] + np.arange(-5, 6)[None, :]) % 365
hand = tot[idx].sum(1) / cnt[idx].sum(1)
rel = np.abs(hand - table[k]) / np.maximum(hand, 1e-9)
print(f"  {gids[k]}: raw recompute vs model table, max rel diff = {rel.max():.3e}")
print(f"    obs per DOY slot before smoothing: min={cnt.min():.0f} max={cnt.max():.0f} "
      f"(15 train water years); after +/-5 smoothing: min={cnt[idx].sum(1).min():.0f}")
if rel.max() > 2e-6:
    fail(f"[4] climatology table differs from a raw recomputation ({rel.max():.2e})")

# DOY folding correctness
print("  DOY index check (0-based, Feb-29 folded):")
for y, mth, dy, want in [(1983, 2, 28, 58), (1983, 3, 1, 59), (1984, 2, 28, 58),
                         (1984, 2, 29, 58), (1984, 3, 1, 59), (1984, 12, 31, 364),
                         (1983, 12, 31, 364), (1984, 1, 1, 0)]:
    got = int(climatology.day_of_year_index(
        np.array([np.datetime64(f"{y}-{mth:02d}-{dy:02d}")]))[0])
    flag = "OK" if got == want else "WRONG"
    print(f"    {y}-{mth:02d}-{dy:02d} -> {got:3d} (expect {want:3d}) {flag}")
    if got != want:
        fail(f"[4] DOY index for {y}-{mth:02d}-{dy:02d} is {got}, expected {want}")
# does slot 58 get double weight in leap years (documented folding)?
leap_feb = cnt[58]
print(f"    slot 58 (Feb 28 + folded Feb 29) has {leap_feb:.0f} obs vs "
      f"slot 59 (Mar 1) {cnt[59]:.0f} -- folding gives slot 58 the extra leap days")

# ============================================================ 5. adversarial inputs
print("\n[5] non-negativity under adversarial inputs")
n, L = 4, 270
adv = [
    ("normal", torch.randn(n, L, 8), torch.randn(n, 10)),
    ("all-zero statics", torch.randn(n, L, 8), torch.zeros(n, 10)),
    ("huge forcings", torch.full((n, L, 8), 1e6), torch.randn(n, 10)),
    ("NaN forcings", torch.full((n, L, 8), float("nan")), torch.randn(n, 10)),
    ("+inf forcings", torch.full((n, L, 8), float("inf")), torch.randn(n, 10)),
    ("-inf forcings", torch.full((n, L, 8), float("-inf")), torch.randn(n, 10)),
]
for name in ("lstm_f", "lstm_a", "lstm_a2", "lstm_c"):
    mdl = lstm.build(name, seed=0).eval()
    line = []
    for lbl, xx, ss in adv:
        qa = torch.randn(n, L)
        mf = torch.zeros(n, L, dtype=torch.bool)
        with torch.no_grad():
            y = mdl(xx, ss, qa, mf)
        fin = bool(torch.isfinite(y).all())
        nneg = bool((y[torch.isfinite(y)] >= 0).all())
        line.append(f"{lbl}:{'ok' if (nneg) else 'NEG'}{'' if fin else '/nonfinite'}")
        if not nneg:
            fail(f"[5] {name} produced a negative prediction on {lbl}")
    print(f"  {name:8s} " + "  ".join(line))
# degenerate single timestep
for name in ("lstm_f", "lstm_a"):
    mdl = lstm.build(name, seed=0).eval()
    with torch.no_grad():
        y = mdl(torch.randn(2, 1, 8), torch.randn(2, 10), torch.randn(2, 1),
                torch.zeros(2, 1, dtype=torch.bool))
    print(f"  {name}: single-timestep window -> shape {tuple(y.shape)}, "
          f"non-negative {bool((y >= 0).all())}")
    if not (y >= 0).all():
        fail(f"[5] {name} negative on a 1-step window")
# climatology / persistence
print(f"  climatology table non-negative: {bool((table >= 0).all())} "
      f"(min {table.min():.6f})")
if (table < 0).any():
    fail("[5] climatology table has a negative entry")
pr = persistence.predict(np.full((3, 10), -5.0, np.float32),
                         np.ones((3, 10), bool), means, np.array([0, 1, 2]))
print(f"  persistence with fully-masked negative AR -> falls back to means, "
      f"non-negative: {bool((pr >= 0).all())}")
if (pr < 0).any():
    fail("[5] persistence returned a negative prediction under full masking")
note_neg = persistence.predict(np.full((1, 3), -5.0, np.float32),
                               np.zeros((1, 3), bool), means, np.array([0]))
print(f"  persistence with UNMASKED negative AR -> {note_neg[0]} "
      f"(carries the input through; cannot occur with real q >= 0)")

# ============================================================ 6. gradients
print("\n[6] gradients finite and nonzero for every parameter")
bv_all = torch.from_numpy(losses.basin_train_variance(bundle))
bvb = bv_all[batch["basin_idx"].long()]
for name in ("lstm_f", "lstm_a", "lstm_a2", "lstm_c"):
    mdl = lstm.build(name, seed=0)
    mdl.zero_grad()
    yh = _ = mdl(T("x"), T("s"), T("q_ar"), batch["mask_flag"])
    out = losses.total_loss(yh, {"y": T("y"), "y_valid": batch["y_valid"],
                                 "prcp_raw": T("prcp_raw"), "tmean_raw": T("tmean_raw")},
                            bvb, q_std=2.74,
                            penalties=mdl.config.penalties,
                            lambda_mb=0.1, lambda_rec=0.1)
    out["loss"].backward()
    dead, nonfinite = [], []
    for pn, pp in mdl.named_parameters():
        if pp.grad is None or float(pp.grad.abs().max()) == 0.0:
            dead.append(pn)
        if pp.grad is not None and not torch.isfinite(pp.grad).all():
            nonfinite.append(pn)
    print(f"  {name:8s} params={sum(1 for _ in mdl.parameters())} "
          f"dead={dead or 'none'} nonfinite={nonfinite or 'none'}")
    if dead or nonfinite:
        fail(f"[6] {name}: dead={dead} nonfinite={nonfinite}")

# is the mask-flag input weight specifically receiving gradient?
# Two regimes: the batch as extracted (no deliberate mask -> flag identically False,
# which is exactly lstm_a's training regime) and a masked batch.
masked = pipeline.extract_windows(bundle, "train", rows=rows,
                                  deliberate_mask=make_mask("iid", len(rows), 0.5, 1000))
mb_t = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
        for k, v in masked.items()}
for name in ("lstm_a", "lstm_a2", "lstm_c"):
    line = []
    for lbl, bb in (("unmasked", batch), ("p=0.5 masked", mb_t)):
        mdl = lstm.build(name, seed=0)
        mdl.zero_grad()
        xx = bb["x"].float(); ss = bb["s"].float()
        yh = mdl(xx, ss, bb["q_ar"].float(), bb["mask_flag"])
        bvv = bv_all[bb["basin_idx"].long()]
        losses.nse_loss(yh, bb["y"].float(), bb["y_valid"], bvv).backward()
        w = mdl.lstm.weight_ih_l0.grad
        line.append((lbl, float(bb["mask_flag"].float().mean()),
                     float(w[:, 18].abs().max()), float(w[:, 19].abs().max())))
    for lbl, mfr, g_ar, g_mf in line:
        print(f"  {name:8s} {lbl:13s} flag_rate={mfr:.3f}  grad|W_ar|={g_ar:.4e}  "
              f"grad|W_maskflag|={g_mf:.4e}")
        if g_ar == 0.0:
            fail(f"[6] {name}: AR input weight receives zero gradient ({lbl})")
        if g_mf == 0.0 and mfr > 0:
            fail(f"[6] {name}: mask-flag weight dead despite a nonzero flag ({lbl})")
note("the mask-flag input weight receives EXACTLY zero gradient whenever the flag is "
     "all-False. For lstm_a (augment=False) that is its entire training regime, so "
     "that weight is never trained yet is active at evaluation when p>0 - see the "
     "separate quantification in the report")

# ============================================================ 7. determinism
print("\n[7] determinism")
a = lstm.build("lstm_a", seed=7).eval()
b2 = lstm.build("lstm_a", seed=7).eval()
c = lstm.build("lstm_a", seed=8).eval()
same = all(torch.equal(p, q) for p, q in zip(a.parameters(), b2.parameters()))
diff = any(not torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))
with torch.no_grad():
    oa, ob, oc = (mm(T("x"), T("s"), T("q_ar"), batch["mask_flag"]) for mm in (a, b2, c))
print(f"  same seed -> identical weights {same}, identical outputs "
      f"{torch.equal(oa, ob)} | different seed -> differs {diff} / "
      f"{not torch.equal(oa, oc)}")
if not (same and torch.equal(oa, ob) and diff and not torch.equal(oa, oc)):
    fail("[7] model seeding is not deterministic/varying as required")

g1 = sample_augmentation(64, 270, np.random.default_rng(0))
g2 = sample_augmentation(64, 270, np.random.default_rng(0))
g3 = sample_augmentation(64, 270, np.random.default_rng(1))
print(f"  augmentation: same seed identical {np.array_equal(g1, g2)}, "
      f"different seed differs {not np.array_equal(g1, g3)}")
if not (np.array_equal(g1, g2) and not np.array_equal(g1, g3)):
    fail("[7] augmentation generator is not deterministic/varying")

# ============================================================ 8. penalties
print("\n[8] penalty terms")
N, LL = 6, 50
valid = torch.ones(N, LL, dtype=torch.bool)
# mass balance: violating vs compliant
p_raw = torch.full((N, LL), 2.0)
mb_bad = losses.mass_balance_penalty(torch.full((N, LL), 5.0), p_raw, valid)
mb_ok = losses.mass_balance_penalty(torch.full((N, LL), 0.5), p_raw, valid)
print(f"  mass balance: Qhat=5 > P=2 -> {mb_bad.item():.6f} (expect 1.5); "
      f"Qhat=0.5 < P=2 -> {mb_ok.item():.6f} (expect 0)")
if abs(mb_bad.item() - 1.5) > 1e-5 or mb_ok.item() != 0.0:
    fail("[8] mass_balance_penalty values wrong")

# recession
t_raw = torch.full((N, LL), -5.0)
p0 = torch.zeros(N, LL)
rising = torch.arange(LL, dtype=torch.float32).repeat(N, 1)
falling = torch.flip(rising, dims=[1])
q_std = 2.74
r_bad = losses.recession_penalty(rising, p0, t_raw, valid, q_std)
r_ok = losses.recession_penalty(falling, p0, t_raw, valid, q_std)
print(f"  recession: monotone rise on P=0,T<0 -> {r_bad.item():.6f} "
      f"(hand: 1.0/{q_std} = {1.0/q_std:.6f}); monotone fall -> {r_ok.item():.6f}")
if abs(r_bad.item() - 1.0 / q_std) > 1e-5 or r_ok.item() != 0.0:
    fail("[8] recession_penalty values wrong")
# warm day must NOT qualify
r_warm = losses.recession_penalty(rising, p0, torch.full((N, LL), 5.0), valid, q_std)
# wet day must NOT qualify
r_wet = losses.recession_penalty(rising, torch.full((N, LL), 3.0), t_raw, valid, q_std)
print(f"  recession gating: warm (T=+5) -> {r_warm.item():.6f}; "
      f"wet (P=3) -> {r_wet.item():.6f} (both must be 0)")
if r_warm.item() != 0.0 or r_wet.item() != 0.0:
    fail("[8] recession_penalty does not gate on P=0 and T<0")

# scale correctness and the single-qualifying-day question
print("  scale correctness / single-qualifying-day inflation:")
q2 = rising * 2.0
r1 = losses.recession_penalty(rising, p0, t_raw, valid, q_std)
r2 = losses.recession_penalty(q2, p0, t_raw, valid, q_std)
print(f"    doubling Qhat doubles the term: {r1.item():.6f} -> {r2.item():.6f} "
      f"(ratio {r2.item()/r1.item():.3f})")
r_std2 = losses.recession_penalty(rising, p0, t_raw, valid, q_std * 2)
print(f"    doubling q_std halves the term: {r1.item():.6f} -> {r_std2.item():.6f} "
      f"(ratio {r_std2.item()/r1.item():.3f}) -> dimensionless in q-SD units")
# one qualifying day in the whole batch, with a large rise
pq = torch.full((1, 4), 5.0)
pq[0, 2] = 0.0
tq = torch.full((1, 4), 5.0)
tq[0, 2] = -1.0
yh = torch.tensor([[0.0, 0.0, 100.0, 0.0]])
r_single = losses.recession_penalty(yh, pq, tq, torch.ones(1, 4, dtype=torch.bool), q_std)
nq = int(((pq[:, 1:] == 0) & (tq[:, 1:] < 0)).sum())
print(f"    batch with exactly {nq} qualifying day and a rise of 100 mm/day -> "
      f"{r_single.item():.4f} (= 100/{q_std} = {100/q_std:.4f})")
r_zero = losses.recession_penalty(yh, torch.full((1, 4), 5.0), torch.full((1, 4), 5.0),
                                  torch.ones(1, 4, dtype=torch.bool), q_std)
print(f"    batch with ZERO qualifying days -> {r_zero.item():.6f} "
      f"(clamp(min=1) denominator, no NaN)")
if not np.isfinite(r_zero.item()) or r_zero.item() != 0.0:
    fail("[8] recession_penalty is not 0 with no qualifying days")
note("recession_penalty pools rise and qualifying-day count over the WHOLE batch "
     f"(mass_balance_penalty averages per window). A batch with 1 qualifying day and "
     f"a large rise yields {r_single.item():.1f}, the same magnitude as a persistent "
     "violation across many days - the term is a batch mean, so it is high-variance "
     "when qualifying support is thin (measured min 70 train days for 08101000)")

# ============================================================ 9. AC6
print("\n[9] lstm_c vs lstm_a2 identical except penalties (independent of the report)")
ca, cb = lstm.CONFIGS["lstm_a2"], lstm.CONFIGS["lstm_c"]
import dataclasses  # noqa: E402
fa, fb = dataclasses.asdict(ca), dataclasses.asdict(cb)
differ = {k: (fa[k], fb[k]) for k in fa if fa[k] != fb[k]}
print(f"  every dataclass field: {sorted(fa)}")
print(f"  differing fields: {differ}")
if set(differ) - {"name", "penalties"}:
    fail(f"[9] lstm_a2/lstm_c differ beyond name+penalties: {differ}")
m1, m2 = lstm.build("lstm_a2", seed=3), lstm.build("lstm_c", seed=3)
sd1, sd2 = m1.state_dict(), m2.state_dict()
same_keys = sorted(sd1) == sorted(sd2)
same_w = all(torch.equal(sd1[k], sd2[k]) for k in sd1)
same_shapes = all(sd1[k].shape == sd2[k].shape for k in sd1)
m1.eval(), m2.eval()
with torch.no_grad():
    same_out = torch.equal(m1(T("x"), T("s"), T("q_ar"), batch["mask_flag"]),
                           m2(T("x"), T("s"), T("q_ar"), batch["mask_flag"]))
print(f"  state_dict keys identical: {same_keys} | shapes identical: {same_shapes} | "
      f"weights bit-identical at seed 3: {same_w} | outputs bit-identical: {same_out}")
print(f"  param counts: lstm_a2={lstm.param_count(m1)} lstm_c={lstm.param_count(m2)}")
print(f"  input_size: a2={ca.input_size} c={cb.input_size} | "
      f"augment: a2={ca.augment} c={cb.augment} | penalties: a2={ca.penalties} c={cb.penalties}")
if not (same_keys and same_w and same_shapes and same_out):
    fail("[9] lstm_a2 and lstm_c are not the same network")
# and the only behavioural difference must be that total_loss adds terms
bat = {"y": T("y"), "y_valid": batch["y_valid"],
       "prcp_raw": T("prcp_raw"), "tmean_raw": T("tmean_raw")}
with torch.no_grad():
    yh = m1(T("x"), T("s"), T("q_ar"), batch["mask_flag"])
l_a2 = losses.total_loss(yh, bat, bvb, 2.74, penalties=False)
l_c = losses.total_loss(yh, bat, bvb, 2.74, penalties=True, lambda_mb=0.1, lambda_rec=0.1)
print(f"  same prediction, loss without penalties={l_a2['loss'].item():.6f} "
      f"with penalties={l_c['loss'].item():.6f} "
      f"(nse identical: {l_a2['nse'].item() == l_c['nse'].item()})")
if l_a2["nse"].item() != l_c["nse"].item():
    fail("[9] the NSE component differs between the two loss configurations")

# ============================================================ 10. extras
print("\n[10] items not covered by the suite")

# 10a nse_loss with zero valid positions
z = torch.zeros(2, 5, dtype=torch.bool)
v = losses.nse_loss(torch.randn(2, 5), torch.randn(2, 5), z, torch.ones(2))
print(f"  nse_loss with ZERO valid positions -> {v.item()} "
      f"(finite: {np.isfinite(v.item())})")
if not np.isfinite(v.item()):
    fail("[10a] nse_loss is not finite when no position is valid")
if v.item() != 0.0:
    note(f"nse_loss returns {v.item()} for an all-invalid batch")
else:
    note("nse_loss returns exactly 0.0 for an all-invalid batch — finite and "
         "gradient-free, but a batch with no supervised days contributes nothing "
         "silently; worth an explicit guard in the training loop")
# gradient of that case
yh_ = torch.randn(2, 5, requires_grad=True)
losses.nse_loss(yh_, torch.randn(2, 5), z, torch.ones(2)).backward()
print(f"    gradient in that case: max|g| = {yh_.grad.abs().max().item()}")

# 10b basin_train_variance uses train days only
bv2 = losses.basin_train_variance(bad)  # bad has val+test set to 1e6
print(f"  basin_train_variance unchanged when val+test are corrupted: "
      f"{np.array_equal(bv_all.numpy(), bv2)}")
if not np.array_equal(bv_all.numpy(), bv2):
    fail("[10b] basin_train_variance is not train-only")
# hand-check one basin from raw
qm = raw_q(gids[0], hucs[0])
vv = [qm[TRAIN[0] + timedelta(days=i)] for i in range((TRAIN[1] - TRAIN[0]).days + 1)
      if qm.get(TRAIN[0] + timedelta(days=i)) is not None]
hv = float(np.var(vv))
print(f"    {gids[0]}: raw train variance={hv:.8f} model={bv_all[0].item():.8f} "
      f"rel={abs(hv-bv_all[0].item())/hv:.2e}")
if abs(hv - bv_all[0].item()) / hv > 2e-6:
    fail("[10b] basin_train_variance differs from a raw recomputation")

# 10c augmentation realized rate vs sampled p
rng = np.random.default_rng(0)
n_a = 4000
ps = []
mm_ = np.zeros((n_a, 270), dtype=bool)
r2 = np.random.default_rng(0)
psamp = r2.uniform(0, 1, size=n_a)
useb = r2.random(n_a) < 0.5
for i in range(n_a):
    sd = int(r2.integers(0, 2**31 - 1))
    from data.masking import block_mask, iid_mask
    mm_[i] = (block_mask if useb[i] else iid_mask)(1, 270, float(psamp[i]), sd)[0]
realized = mm_.mean(axis=1)
dev = np.abs(realized - psamp)
print(f"  augmentation: |realized - sampled p| mean={dev.mean():.5f} "
      f"p95={np.quantile(dev,0.95):.5f} max={dev.max():.5f}")
print(f"    iid  windows: max deviation {dev[~useb].max():.5f} "
      f"(binomial sd at p=0.5 is {np.sqrt(0.25/270):.5f})")
print(f"    block windows: max deviation {dev[useb].max():.5f} "
      f"(exact round(p*270)/270, so <= {0.5/270:.5f})")
if dev.max() > 0.15:
    fail(f"[10c] augmentation realized rate deviates by {dev.max():.3f} from sampled p")

# 10d prcp_raw / tmean_raw genuinely raw
print("  prcp_raw / tmean_raw carry RAW units (penalties are meaningless otherwise):")
o_n = pipeline.extract_windows(bundle, "train", rows=np.arange(4), normalize=True)
o_r = pipeline.extract_windows(bundle, "train", rows=np.arange(4), normalize=False)
fi = bundle["dynamic_features"]
same_raw = (np.array_equal(o_n["prcp_raw"], o_r["prcp_raw"])
            and np.array_equal(o_n["tmean_raw"], o_r["tmean_raw"]))
eq_unnorm = np.array_equal(o_r["x"][..., fi.index("prcp")], o_r["prcp_raw"])
neq_norm = not np.allclose(o_n["x"][..., fi.index("prcp")], o_n["prcp_raw"])
print(f"    identical whether normalize=True or False: {same_raw}")
print(f"    equals the unnormalized x prcp column: {eq_unnorm}")
print(f"    differs from the NORMALIZED x prcp column: {neq_norm}")
print(f"    prcp_raw min={o_n['prcp_raw'].min():.3f} max={o_n['prcp_raw'].max():.3f} "
      f"(mm/day, must be >= 0) | tmean_raw min={o_n['tmean_raw'].min():.2f} "
      f"max={o_n['tmean_raw'].max():.2f} (degC)")
if not (same_raw and eq_unnorm and neq_norm):
    fail("[10d] prcp_raw/tmean_raw are not genuinely raw")
if o_n["prcp_raw"].min() < 0:
    fail("[10d] prcp_raw has negative precipitation")
# cross-check against the raw text file
k = int(o_n["basin_idx"][0])
s0 = int(o_n["start_idx"][0])
fp = FORCING / hucs[k] / f"{gids[k]}_lump_cida_forcing_leap.txt"
lines = fp.read_text().splitlines()[4:]
rawmap = {}
for ln in lines:
    f = ln.split()
    if f:
        rawmap[date(int(f[0]), int(f[1]), int(f[2]))] = (float(f[5]),
                                                         0.5 * (float(f[8]) + float(f[9])))
bad_p = bad_t = 0
for i in range(270):
    dd = dates[s0 + i].astype(object)
    rp, rt = rawmap[dd]
    if abs(float(o_n["prcp_raw"][0, i]) - rp) > 1e-4:
        bad_p += 1
    if abs(float(o_n["tmean_raw"][0, i]) - rt) > 1e-4:
        bad_t += 1
print(f"    vs RAW forcing text for {gids[k]} start={s0}: prcp mismatches={bad_p}, "
      f"tmean mismatches={bad_t} (of 270)")
if bad_p or bad_t:
    fail(f"[10d] raw channels disagree with the forcing file ({bad_p}/{bad_t})")

# 10e swe really is all-zero (justifies A7)
print("  A7: swe all-zero in the raw Daymet lumped forcings?")
tot_rows = nonzero = 0
for gid, huc in zip(gids, hucs):
    fp = FORCING / huc / f"{gid}_lump_cida_forcing_leap.txt"
    for ln in fp.read_text().splitlines()[4:]:
        f = ln.split()
        if f:
            tot_rows += 1
            if float(f[7]) != 0.0:
                nonzero += 1
print(f"    {tot_rows} raw rows across 30 basins, nonzero swe = {nonzero}")
if nonzero:
    fail(f"[10e] swe is NOT all-zero ({nonzero} nonzero values) - A7 premise wrong")
print(f"    cached dynamic features ({len(fi)}): {fi}")
if "swe" in fi:
    fail("[10e] swe is still a cached dynamic feature")

print("\n" + "=" * 76)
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
