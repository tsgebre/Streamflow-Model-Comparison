# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Validation SD(ΔNSE) and MDE for the primary pair (T-014; backlog item 6).

Pre-registration requirement (design.md §k / A1.3): SD(ΔNSE) is estimated from
the VALIDATION split only, run through the adopted test's power curve, and the
resulting minimum detectable effect in NSE units is published BEFORE the first
test evaluation. This tool does exactly that and must be run after the training
grid (backlog item 5) and before any test evaluation.

Definitions, all pinned in advance:
  * Primary pair and condition: hybrid_b − lstm_a2 at iid p = 1.0 (the primary
    contrast's masking condition; deterministic mask, so no mask-seed loop).
  * Per-basin ΔNSE: per-basin VALIDATION NSE (full validation window set,
    warm-up excluded), averaged over the 3 training seeds per system, then
    differenced per basin. 30 values.
  * SD(ΔNSE): across-basin sample SD (ddof = 1) of those 30 paired values —
    the SD unit in which the A1 power simulations were run.
  * MDE_NSE = 0.60 × SD(ΔNSE): the standardized MDE of the ADOPTED exact
    block sign-flip permutation test at α = 0.05 two-sided, power 0.80, ρ = 0.2,
    as measured by the A1/A3 simulations and pinned in design.md §k. The
    independent-pairs figure (0.523) is deliberately not used (A1.3).

Reads model checkpoints from runs/ (best.pt selected by the A17 criterion);
touches ONLY train and validation data via train.safe_extract — the test split
is structurally unreachable. Writes results/validation_mde.md (deterministic:
no wall-clock, no timestamps).
"""

from __future__ import annotations

import sys

import numpy as np
import torch

import train
from data import pipeline
from data.config import RESULTS_DIR, SEQ_LEN

OUT_MD = RESULTS_DIR / "validation_mde.md"

PRIMARY_PAIR = ("hybrid_b", "lstm_a2")
SEEDS = (0, 1, 2)
# Standardized MDE of the adopted exact block sign-flip test (alpha = 0.05
# two-sided, power 0.80, rho = 0.2), pinned in design.md §k (A1.3 table).
STANDARDIZED_MDE_SD = 0.60


def per_basin_val_nse_full_mask(model, bundle, n_basins: int) -> np.ndarray:
    """Per-basin validation NSE at iid p = 1.0: every AR position deliberately
    withheld (deterministic at this level). Streaming accumulators as in
    train.validation_nse, with the full mask supplied per batch."""
    model.eval()
    table_n = len(bundle["windows"]["val"])
    sse = np.zeros(n_basins)
    s_y = np.zeros(n_basins)
    s_y2 = np.zeros(n_basins)
    n = np.zeros(n_basins)
    with torch.no_grad():
        for lo in range(0, table_n, train.VAL_BATCH):
            rows = np.arange(lo, min(lo + train.VAL_BATCH, table_n))
            full_mask = np.ones((len(rows), SEQ_LEN), dtype=bool)
            b = train.to_tensors(train.safe_extract(
                bundle, "val", rows=rows, deliberate_mask=full_mask))
            if not bool(b["mask_flag"].all()):
                raise RuntimeError("p = 1.0 evaluation: mask_flag not all True")
            y_hat = train.forward(model, b).double().numpy()
            y = b["y"].double().numpy()
            valid = b["y_valid"].numpy()
            basin = b["basin_idx"].numpy()
            for bi in np.unique(basin):
                sel = basin == bi
                v = valid[sel]
                yy = y[sel][v]
                pp = y_hat[sel][v]
                sse[bi] += ((pp - yy) ** 2).sum()
                s_y[bi] += yy.sum()
                s_y2[bi] += (yy ** 2).sum()
                n[bi] += v.sum()
    nse = np.full(n_basins, np.nan)
    for bi in range(n_basins):
        denom = s_y2[bi] - (s_y[bi] ** 2) / n[bi] if n[bi] >= 2 else 0.0
        if denom > 0:
            nse[bi] = 1.0 - sse[bi] / denom
    if np.isnan(nse).any():
        raise RuntimeError("validation NSE undefined for at least one basin")
    return nse


def load_checkpoint(system: str, seed: int, bundle) -> torch.nn.Module:
    model = train.build_model(system, bundle, seed)
    ckpt_dir = train.RUNS_DIR / train.run_dir_name(system, seed, 0.0, 0.0)
    path = ckpt_dir / "best.pt"
    if not path.exists():
        raise SystemExit(
            f"missing checkpoint {path}; run the training grid (backlog item 5) "
            "before computing validation statistics")
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model


def main() -> int:
    bundle = pipeline.load()
    n_basins = len(bundle["gauge_ids"])

    seed_means = {}
    for system in PRIMARY_PAIR:
        per_seed = []
        for seed in SEEDS:
            model = load_checkpoint(system, seed, bundle)
            nse = per_basin_val_nse_full_mask(model, bundle, n_basins)
            per_seed.append(nse)
            print(f"[mde] {system} seed {seed}: per-basin val NSE at p=1.0 "
                  f"computed", flush=True)
        seed_means[system] = np.mean(np.stack(per_seed), axis=0)

    delta = seed_means[PRIMARY_PAIR[0]] - seed_means[PRIMARY_PAIR[1]]
    sd = float(np.std(delta, ddof=1))
    mde_nse = STANDARDIZED_MDE_SD * sd

    L = []
    A = L.append
    A("# Validation SD(ΔNSE) and minimum detectable effect (pre-registered, A1.3)")
    A("")
    A("Published BEFORE the first test evaluation, as design.md §k requires. "
      "Computed by `compute_validation_stats.py` from the trained checkpoints "
      "on the **validation split only**; the test split was not touched and "
      "`results/run_ledger.md` is unchanged.")
    A("")
    A("- Primary pair and condition: `hybrid_b` − `lstm_a2` at iid *p* = 1.0 "
      "(deterministic mask; assimilation identically zero by §g).")
    A("- Per-basin ΔNSE: per-basin validation NSE, 3-seed mean per system, "
      "paired difference per basin (30 values).")
    A(f"- **SD(ΔNSE) = {sd:.6f}** (across-basin sample SD, ddof = 1).")
    A(f"- Adopted test's standardized MDE (α = 0.05 two-sided, power 0.80, "
      f"ρ = 0.2, design.md §k): {STANDARDIZED_MDE_SD:.2f} SD.")
    A(f"- **MDE in NSE units: {mde_nse:.6f}** "
      f"(= {STANDARDIZED_MDE_SD:.2f} × {sd:.6f}).")
    A("")
    A("Interpretation constraint (fixed in advance): a primary result smaller "
      "than this MDE — including a null — is read against this detection floor, "
      "never as evidence of equivalence.")
    A("")
    OUT_MD.write_text("\n".join(L) + "\n")
    print(f"[mde] wrote {OUT_MD}: SD={sd:.6f}, MDE_NSE={mde_nse:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
