# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Single-run training driver (T-014; executes under backlog item 5).

Implements docs/design.md §(i) exactly, with amendments A6 (training-time masking
augmentation), A9 (per-epoch recession qualifying-day logging for lstm_c), A16
(λ arguments accepted only for lstm_c) and A17 (early stopping on basin-averaged
validation NSE at p = 0, full validation window set, patience 5, best checkpoint
restored) from docs/design_amendments_pending.md.

    python3 -m train --system lstm_a2 --seed 0
    python3 -m train --system lstm_c --seed 0 --lambda-mb 0.1 --lambda-rec 0.01

Budget (§i): batch 256, <= 40,000 train windows per epoch sampled without
replacement (156 batches x 256 = 39,936, matching the profiled budget), max 30
epochs, Adam lr 1e-3, basin-averaged NSE loss with per-basin train-variance
normalization; penalties only for lstm_c at the CLI-supplied λ.

Determinism: the run seed fixes weight init (torch.manual_seed inside the model
builders) and, via per-epoch generators seeded with (seed, epoch), the window
order and augmentation draws — so a run is reproducible and an epoch's sampling
does not depend on how earlier epochs were interrupted.

STRUCTURAL GUARD: the test split is unreachable from this module. Every window
extraction goes through `safe_extract`, which raises before touching the bundle if
the test split is requested. Test evaluation belongs exclusively to
src/evaluate_test.py under the §(l) ledger gate.

Outputs per run, under runs/<name>/ (gitignored):
  run.json   full config, git commit, config SHA-256, per-epoch table, best epoch
  best.pt    state dict of the best-validation checkpoint
Wall-clock is printed to stdout and recorded only inside the gitignored run.json,
never in any results/ artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import losses
from data import pipeline
from data.config import PROJECT_ROOT, SEQ_LEN
from data.normalize import Normalizer
from models import hybrid, lstm
from models.augment import sample_augmentation

# --- §(i) budget: single source for this module; changing any value here without
# --- a design amendment is drift.
BATCH = 256
WINDOWS_PER_EPOCH = 40_000
MAX_EPOCHS = 30
LR = 1e-3
PATIENCE = 5
VAL_BATCH = 256

SYSTEMS = ("lstm_f", "lstm_a", "lstm_a2", "lstm_c", "hybrid_b")
LAMBDA_GRID = (0.0, 0.01, 0.1, 1.0)  # §(h); searched per A16 by run_grid.py
RUNS_DIR = PROJECT_ROOT / "runs"


# --------------------------------------------------------------------------- #
# Structural guards and small pure helpers (unit-tested in tests/test_training.py)
# --------------------------------------------------------------------------- #


def safe_extract(bundle, split: str, **kw):
    """The ONLY window-extraction path in this module.

    Raises before any data access if the test split is requested: training-phase
    code must be structurally unable to touch it (§l). This is a guard, not a
    convention — tests/test_training.py asserts the raise.
    """
    if split == "test":
        raise RuntimeError(
            "test split requested from training code; refusing (design.md §l — "
            "test evaluation happens only via evaluate_test.py under the ledger)")
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}")
    return pipeline.extract_windows(bundle, split, **kw)


def validate_lambda_args(system: str, lambda_mb: float | None,
                         lambda_rec: float | None) -> tuple[float, float]:
    """A16: λ arguments are meaningful only for lstm_c; reject them elsewhere."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; have {list(SYSTEMS)}")
    if system == "lstm_c":
        if lambda_mb is None or lambda_rec is None:
            raise ValueError("lstm_c requires --lambda-mb and --lambda-rec "
                             "(selected per amendment A16)")
        return float(lambda_mb), float(lambda_rec)
    if lambda_mb is not None or lambda_rec is not None:
        raise ValueError(f"{system} takes no λ arguments; penalties apply only to "
                         "lstm_c (design.md §h)")
    return 0.0, 0.0


def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
    """Deterministic per-(run seed, epoch) stream for window order and
    augmentation draws — independent of how earlier epochs ran."""
    return np.random.default_rng((int(seed), int(epoch)))


def sample_epoch_rows(table_n: int, rng: np.random.Generator) -> np.ndarray:
    """The epoch's window rows: <= 40,000 sampled once, without replacement,
    truncated to whole batches (156 x 256 = 39,936 at the real table size)."""
    n = min(WINDOWS_PER_EPOCH, table_n)
    n -= n % BATCH
    return rng.choice(table_n, size=n, replace=False)


class EarlyStopper:
    """A17: patience on the validation scalar; strict improvement; best restored.

    update(score) returns True when training should stop (PATIENCE consecutive
    epochs without strict improvement since the best).
    """

    def __init__(self, patience: int = PATIENCE):
        self.patience = patience
        self.best_score = -float("inf")
        self.best_epoch = -1
        self.stale = 0
        self.n_seen = 0

    def update(self, score: float) -> bool:
        epoch = self.n_seen
        self.n_seen += 1
        if score > self.best_score:
            self.best_score, self.best_epoch, self.stale = score, epoch, 0
            return False
        self.stale += 1
        return self.stale >= self.patience


def run_dir_name(system: str, seed: int, lambda_mb: float,
                 lambda_rec: float) -> str:
    if system == "lstm_c":
        return f"{system}_seed{seed}_mb{lambda_mb:g}_rec{lambda_rec:g}"
    return f"{system}_seed{seed}"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else f"error: {out.stderr.strip()}"
    except Exception as e:  # git absent — recorded, not fatal
        return f"unavailable: {e}"


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Model plumbing
# --------------------------------------------------------------------------- #


def build_model(system: str, bundle: dict, seed: int):
    if system == "hybrid_b":
        return hybrid.build_from_bundle(bundle, seed=seed)
    return lstm.build(system, seed=seed)


def to_tensors(d: dict) -> dict:
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
            for k, v in d.items()}


def forward(model, b: dict) -> torch.Tensor:
    if model.config.name == "hybrid_b":
        return model(b["x"].float(), b["s"].float(), b["q_ar"].float(),
                     b["mask_flag"], prcp_raw=b["prcp_raw"].float(),
                     tmean_raw=b["tmean_raw"].float(),
                     pet_raw=b["pet_raw"].float())
    if model.config.use_ar:
        return model(b["x"].float(), b["s"].float(), b["q_ar"].float(),
                     b["mask_flag"])
    return model(b["x"].float(), b["s"].float())


# --------------------------------------------------------------------------- #
# A17 validation scalar: basin-averaged validation NSE at p = 0
# --------------------------------------------------------------------------- #


def validation_nse(model, bundle, n_basins: int) -> tuple[float, np.ndarray]:
    """Streaming per-basin NSE over the FULL validation window set, p = 0
    (no deliberate mask). float64 accumulators; O(1) memory in the window count."""
    model.eval()
    table_n = len(bundle["windows"]["val"])
    sse = np.zeros(n_basins)
    s_y = np.zeros(n_basins)
    s_y2 = np.zeros(n_basins)
    n = np.zeros(n_basins)
    with torch.no_grad():
        for lo in range(0, table_n, VAL_BATCH):
            rows = np.arange(lo, min(lo + VAL_BATCH, table_n))
            b = to_tensors(safe_extract(bundle, "val", rows=rows))
            y_hat = forward(model, b).double().numpy()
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
    model.train()
    nse = np.full(n_basins, np.nan)
    for bi in range(n_basins):
        if n[bi] < 2:
            continue
        denom = s_y2[bi] - (s_y[bi] ** 2) / n[bi]
        if denom <= 0:
            continue
        nse[bi] = 1.0 - sse[bi] / denom
    if np.isnan(nse).any():
        raise RuntimeError(
            f"validation NSE undefined for basin indices {np.where(np.isnan(nse))[0]}")
    return float(nse.mean()), nse


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def run(system: str, seed: int, lambda_mb: float | None = None,
        lambda_rec: float | None = None, runs_dir: Path = RUNS_DIR,
        max_epochs: int = MAX_EPOCHS) -> dict:
    lam_mb, lam_rec = validate_lambda_args(system, lambda_mb, lambda_rec)
    bundle = pipeline.load()
    n_basins = len(bundle["gauge_ids"])
    basin_var = torch.from_numpy(losses.basin_train_variance(bundle))
    q_std = Normalizer.from_dict(bundle["norm"]).q_std

    model = build_model(system, bundle, seed)
    augment = bool(model.config.augment)
    penalties = bool(model.config.penalties)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    table_n = len(bundle["windows"]["train"])

    cfg = {
        "system": system, "seed": seed,
        "lambda_mb": lam_mb, "lambda_rec": lam_rec,
        "augment": augment, "penalties": penalties,
        "batch": BATCH, "windows_per_epoch": WINDOWS_PER_EPOCH,
        "max_epochs": max_epochs, "lr": LR, "patience": PATIENCE,
        "seq_len": SEQ_LEN, "loss": "basin-averaged NSE (+ penalties if lstm_c)",
        "validation": "basin-averaged val NSE at p=0, full window set (A17)",
        "torch": torch.__version__, "numpy": np.__version__,
    }
    out_dir = runs_dir / run_dir_name(system, seed, lam_mb, lam_rec)
    out_dir.mkdir(parents=True, exist_ok=True)

    stopper = EarlyStopper(PATIENCE)
    best_state = None
    epochs_log = []
    print(f"[train] {out_dir.name}: start", flush=True)

    for epoch in range(max_epochs):
        t0 = time.perf_counter()
        rng = epoch_rng(seed, epoch)
        rows = sample_epoch_rows(table_n, rng)
        model.train()
        agg = {"loss": 0.0, "nse": 0.0, "mb": 0.0, "rec": 0.0}
        rec_days = 0
        n_batches = len(rows) // BATCH
        for i in range(n_batches):
            batch_rows = rows[i * BATCH:(i + 1) * BATCH]
            mask = (sample_augmentation(BATCH, SEQ_LEN, rng) if augment else None)
            b = to_tensors(safe_extract(bundle, "train", rows=batch_rows,
                                        deliberate_mask=mask))
            y_hat = forward(model, b)
            bv = basin_var[b["basin_idx"].long()].float()
            out = losses.total_loss(y_hat, b, bv, q_std=q_std,
                                    penalties=penalties,
                                    lambda_mb=lam_mb, lambda_rec=lam_rec)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            for k in ("loss", "nse", "mb", "rec"):
                agg[k] += float(out[k])
            if penalties:
                rec_days += int(out["rec_n_days"])  # A9 per-epoch logging

        val_scalar, _ = validation_nse(model, bundle, n_basins)
        stop = stopper.update(val_scalar)
        if stopper.best_epoch == epoch:
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        row = {
            "epoch": epoch,
            **{k: agg[k] / n_batches for k in agg},
            "rec_qualifying_days": rec_days if penalties else None,
            "val_nse": val_scalar,
            "epoch_s": time.perf_counter() - t0,
        }
        epochs_log.append(row)
        print(f"[train] {out_dir.name}: epoch {epoch} "
              f"loss {row['loss']:.4f} val_nse {val_scalar:.4f} "
              f"({row['epoch_s']:.0f}s)", flush=True)
        if stop:
            print(f"[train] {out_dir.name}: early stop at epoch {epoch} "
                  f"(best {stopper.best_epoch})", flush=True)
            break

    if best_state is None:
        raise RuntimeError("no best checkpoint recorded; validation never ran")
    torch.save(best_state, out_dir / "best.pt")
    record = {
        "config": cfg,
        "git_commit": git_commit(),
        "config_sha256": config_sha256(cfg),
        "epochs": epochs_log,
        "best_epoch": stopper.best_epoch,
        "best_val_nse": stopper.best_score,
        "stopped_epoch": epochs_log[-1]["epoch"],
        "completed": True,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    print(f"[train] {out_dir.name}: done; best epoch {stopper.best_epoch}, "
          f"best val NSE {stopper.best_score:.4f}", flush=True)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    ap.add_argument("--lambda-mb", type=float, default=None)
    ap.add_argument("--lambda-rec", type=float, default=None)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                    help="debug override; the §(i) budget is the default")
    a = ap.parse_args(argv)
    try:
        validate_lambda_args(a.system, a.lambda_mb, a.lambda_rec)
    except ValueError as e:
        ap.error(str(e))
    run(a.system, a.seed, a.lambda_mb, a.lambda_rec, max_epochs=a.max_epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
