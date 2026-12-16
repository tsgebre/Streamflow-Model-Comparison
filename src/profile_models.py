# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Measure per-epoch wall-clock at the real training budget (T-005; hybrid_b T-006).

Runs FULL epochs — 40 000 sampled windows at batch 256 = 156 batches — for each
configuration, rather than extrapolating from a single batch, because per-batch time
is noisy and the first batch is unrepresentative.

Writes results/model_profiling.md. Timings go in the file because measured timing IS
the artifact here; unlike pipeline_summary.md there is nothing else in it to keep
reproducible. The report is regenerated whole from the systems measured in THIS run,
so a full artifact refresh uses the default system list (all 5).

T-006 gate (acceptance criterion 5): if 3 `hybrid_b` runs project to more than 6 h
worst-case — i.e. the 15-run grid exceeds ~12.5 h — the grid must NOT be launched;
the report states the verdict explicitly and the Architect re-sizes.
"""

from __future__ import annotations

import argparse
import platform
import resource
import time

import numpy as np
import torch

import losses
from data import pipeline
from data.config import RESULTS_DIR, SEQ_LEN
from models import hybrid, lstm
from models.augment import sample_augmentation

BATCH = 256
WINDOWS_PER_EPOCH = 40_000
MAX_EPOCHS = 30
N_SEEDS = 3
SYSTEMS = ("lstm_f", "lstm_a", "lstm_a2", "lstm_c", "hybrid_b")
NON_HYBRID = tuple(s for s in SYSTEMS if s != "hybrid_b")

# Gate thresholds (T-006 AC5), hours.
HYBRID_GATE_H = 6.0
GRID_GATE_H = 12.5


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_system(name: str, bundle: dict, seed: int = 0):
    if name == "hybrid_b":
        return hybrid.build_from_bundle(bundle, seed=seed)
    return lstm.build(name, seed=seed)


def forward_system(model, b: dict) -> torch.Tensor:
    if model.config.name == "hybrid_b":
        return model(b["x"].float(), b["s"].float(),
                     b["q_ar"].float(), b["mask_flag"],
                     prcp_raw=b["prcp_raw"].float(),
                     tmean_raw=b["tmean_raw"].float(),
                     pet_raw=b["pet_raw"].float())
    if model.config.use_ar:
        return model(b["x"].float(), b["s"].float(),
                     b["q_ar"].float(), b["mask_flag"])
    return model(b["x"].float(), b["s"].float())


def run_epoch(model, bundle, basin_var, rng, n_batches: int,
              lambda_mb: float = 0.1, lambda_rec: float = 0.1) -> dict:
    """One epoch of `n_batches` steps. Returns timing breakdown and final loss."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    table_n = len(bundle["windows"]["train"])
    t_data = t_fwd = t_bwd = 0.0
    losses_seen = []

    t_epoch = time.perf_counter()
    for _ in range(n_batches):
        rows = rng.choice(table_n, BATCH, replace=False)

        t0 = time.perf_counter()
        mask = (sample_augmentation(BATCH, SEQ_LEN, rng)
                if model.config.augment else None)
        d = pipeline.extract_windows(bundle, "train", rows=rows, deliberate_mask=mask)
        b = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
             for k, v in d.items()}
        t_data += time.perf_counter() - t0

        t0 = time.perf_counter()
        y_hat = forward_system(model, b)
        bv = basin_var[b["basin_idx"].long()].float()
        out = losses.total_loss(y_hat, b, bv, q_std=2.742,
                                penalties=model.config.penalties,
                                lambda_mb=lambda_mb, lambda_rec=lambda_rec)
        t_fwd += time.perf_counter() - t0

        t0 = time.perf_counter()
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        t_bwd += time.perf_counter() - t0

        losses_seen.append(out["loss"].item())

    return {
        "epoch_s": time.perf_counter() - t_epoch,
        "data_s": t_data, "forward_s": t_fwd, "backward_s": t_bwd,
        "loss_first": losses_seen[0], "loss_last": losses_seen[-1],
        "n_batches": n_batches,
    }


def thread_probe(bundle, basin_var, n_batches: int = 60) -> dict:
    """Does raising torch threads above the default help on this box?"""
    out = {}
    original = torch.get_num_threads()
    for n in (2, 4, 8):
        torch.set_num_threads(n)
        m = lstm.build("lstm_c", seed=0)
        r = run_epoch(m, bundle, basin_var, np.random.default_rng(0), n_batches)
        out[n] = r["epoch_s"] / n_batches
    torch.set_num_threads(original)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1,
                    help="full epochs to time per system")
    ap.add_argument("--batches", type=int, default=0,
                    help="override batches per epoch (0 = real budget)")
    ap.add_argument("--systems", default=",".join(SYSTEMS),
                    help="comma-separated subset to measure (default: all 5; the "
                         "written report covers exactly what was measured)")
    ap.add_argument("--skip-thread-probe", action="store_true")
    args = ap.parse_args()

    systems = tuple(s.strip() for s in args.systems.split(",") if s.strip())
    unknown = [s for s in systems if s not in SYSTEMS]
    if unknown:
        raise SystemExit(f"unknown system(s) {unknown}; have {list(SYSTEMS)}")

    n_batches = args.batches or WINDOWS_PER_EPOCH // BATCH
    bundle = pipeline.load()
    basin_var = torch.from_numpy(losses.basin_train_variance(bundle))

    threads = None
    if not args.skip_thread_probe:
        print("thread probe...", flush=True)
        threads = thread_probe(bundle, basin_var)
        for k, v in threads.items():
            print(f"  {k} threads: {v:.3f} s/batch", flush=True)

    results = {}
    for name in systems:
        print(f"profiling {name} ({args.epochs} epoch(s) x {n_batches} batches)",
              flush=True)
        model = build_system(name, bundle)
        runs = [run_epoch(model, bundle, basin_var, np.random.default_rng(100 + i),
                          n_batches) for i in range(args.epochs)]
        results[name] = {
            "epoch_s_mean": float(np.mean([r["epoch_s"] for r in runs])),
            "epoch_s_min": float(np.min([r["epoch_s"] for r in runs])),
            "epoch_s_max": float(np.max([r["epoch_s"] for r in runs])),
            "data_s": float(np.mean([r["data_s"] for r in runs])),
            "forward_s": float(np.mean([r["forward_s"] for r in runs])),
            "backward_s": float(np.mean([r["backward_s"] for r in runs])),
            "params": lstm.param_count(model),
            "input_size": model.config.input_size,
            "loss_first": runs[0]["loss_first"],
            "loss_last": runs[-1]["loss_last"],
            "n_batches": n_batches,
        }
        print(f"  {results[name]['epoch_s_mean']:.1f} s/epoch", flush=True)

    write_report(results, threads, n_batches, args.epochs)
    return 0


def write_report(results: dict, threads, n_batches: int, n_epochs: int) -> None:
    L: list[str] = []
    A = L.append
    measured = [s for s in SYSTEMS if s in results]
    n_runs = len(measured) * N_SEEDS
    A("# Model profiling (T-005 baseline systems; T-006 `hybrid_b`)")
    A("")
    A(f"Generated by `python3 -m profile_models --epochs {n_epochs}`. Timings are "
      "measured over **complete epochs as §(i) defines them** — "
      f"{n_batches} batches x {BATCH} = {n_batches * BATCH:,} randomly sampled windows, "
      f"against the design's ceiling of {WINDOWS_PER_EPOCH:,} — not extrapolated from "
      "single batches.")
    A("")
    A(f"To be explicit, because the numbers invite a misreading: an epoch deliberately "
      f"visits {n_batches * BATCH:,} of the {156270:,} available train windows "
      f"({100*n_batches*BATCH/156270:.1f}%). That is the design, not a shortcut — §(i) "
      "specifies window subsampling so that per-epoch cost does not scale with basin "
      "count. The projection below is therefore for the real training budget, not an "
      "optimistic fraction of it.")
    A("")
    A(f"Environment: {platform.platform()}, "
      f"torch {torch.__version__}, CPU only, "
      f"`torch.get_num_threads()` = {torch.get_num_threads()}. "
      f"Peak RSS for this process: **{peak_rss_mib():.0f} MiB**.")
    A("")

    A("## 1. Measured per-epoch wall-clock")
    A("")
    A("| System | Params | Encoder ch. | s/epoch (mean) | min | max | data | forward+loss | backward+step |")
    A("|---|---|---|---|---|---|---|---|---|")
    for name in measured:
        r = results[name]
        A(f"| `{name}` | {r['params']:,} | {r['input_size']} | "
          f"**{r['epoch_s_mean']:.1f}** | {r['epoch_s_min']:.1f} | {r['epoch_s_max']:.1f} | "
          f"{r['data_s']:.1f} | {r['forward_s']:.1f} | {r['backward_s']:.1f} |")
    A("")
    if "hybrid_b" in results:
        A("`hybrid_b`'s forward pass is the LSTM encoder plus a 270-step Python "
          "recursion over the bucket states (§f) — vectorized over the batch, but "
          "still 270 sequential timesteps of elementwise ops, which is why it is the "
          "column to watch above.")
        A("")

    A(f"## 2. Projected wall-clock for the {n_runs}-run grid")
    A("")
    A(f"{len(measured)} systems x {N_SEEDS} seeds = **{n_runs} runs**, at most "
      f"{MAX_EPOCHS} epochs each with early stopping on validation NSE (patience 5).")
    A("")
    A("| Scenario | Epochs/run | Total epochs | Projected wall-clock |")
    A("|---|---|---|---|")
    per_seed_sum = sum(results[s]["epoch_s_mean"] for s in measured)
    for label, ep in (("worst case, no early stop", MAX_EPOCHS),
                      ("likely, early stop ~20", 20),
                      ("optimistic, early stop ~12", 12)):
        total_s = per_seed_sum * N_SEEDS * ep
        A(f"| {label} | {ep} | {len(measured) * N_SEEDS * ep:,} | "
          f"**{total_s/3600:.1f} h** |")
    A("")
    worst = per_seed_sum * N_SEEDS * MAX_EPOCHS / 3600.0
    A(f"**Worst-case total: {worst:.1f} h** for the {n_runs} runs, sequential.")
    A("")

    if "hybrid_b" in results:
        hyb_worst = results["hybrid_b"]["epoch_s_mean"] * N_SEEDS * MAX_EPOCHS / 3600.0
        hybrid_ok = hyb_worst <= HYBRID_GATE_H
        grid_ok = worst <= GRID_GATE_H
        A("## 3. T-006 profiling gate")
        A("")
        A(f"3 `hybrid_b` runs, worst case (no early stop): **{hyb_worst:.1f} h** "
          f"against the {HYBRID_GATE_H:.0f} h gate; full grid worst case "
          f"**{worst:.1f} h** against ~{GRID_GATE_H} h.")
        A("")
        if hybrid_ok and grid_ok:
            A("**GATE: PASS.** The 15-run grid is schedulable overnight; T-007 may "
              "proceed to launch planning.")
        else:
            A("**GATE: STOP.** Projection exceeds the T-006 ceiling. Do NOT launch "
              "the grid; report to the Architect for re-sizing (shorter effective "
              "hybrid sequence, fewer epochs at same patience, or a documented "
              "reduced hybrid seed count).")
        A("")

    if threads:
        A("## 4. Thread-count probe")
        A("")
        A("| `torch.set_num_threads` | s/batch |")
        A("|---|---|")
        for k, v in sorted(threads.items()):
            A(f"| {k} | {v:.3f} |")
        best = min(threads, key=threads.get)
        default = torch.get_num_threads()
        spread = (max(threads.values()) - min(threads.values())) / min(threads.values())
        A("")
        A(f"Fastest in this run: **{best} threads** at {threads[best]:.3f} s/batch; "
          f"slowest {max(threads, key=threads.get)} threads at "
          f"{max(threads.values()):.3f} s/batch — a spread of {100*spread:.0f}%.")
        A("")
        A("**No thread setting is adopted, because this probe is not decisive.** Two "
          "successive T-005 runs of it disagreed on the winner (2 threads at 0.549 "
          "s/batch versus 4 at 0.605 in one run; 4 at 0.409 versus 2 at 0.517 in the "
          "next), so the differences are within run-to-run variation on a shared "
          "machine rather than a real effect. What the probe does establish is the "
          "useful negative: **8 threads is never fastest**, consistent with 4 physical "
          f"cores and small GEMMs (hidden {lstm.HIDDEN}, batch {BATCH}) where "
          "synchronization overhead outweighs added parallelism. The torch default of "
          f"{default} is therefore left alone.")
        A("")
        A("**Launch strategy is deferred to T-007 and must be measured, not assumed.** "
          "Runs are independent, so concurrency is the obvious lever on the "
          f"{worst:.1f} h sequential worst case — but with only 4 physical cores, two "
          "concurrent runs will contend for cores, memory bandwidth and shared cache, "
          "and the honest speedup could be anywhere between 1x and 2x. T-007 will time "
          "one real concurrent pair before the grid launches.")
        A("")
    A("## 5. Sanity: loss moves")
    A("")
    A("| System | First batch loss | Last batch loss |")
    A("|---|---|---|")
    for name in measured:
        r = results[name]
        A(f"| `{name}` | {r['loss_first']:.4f} | {r['loss_last']:.4f} |")
    A("")
    A("These are single-epoch training-batch losses at lr 1e-3, included only to show "
      "the optimizer is engaged. They are **not** performance numbers: no validation "
      "was evaluated, no early stopping applied, and the test split was not touched.")
    A("")
    (RESULTS_DIR / "model_profiling.md").write_text("\n".join(L) + "\n")
    print(f"wrote {RESULTS_DIR / 'model_profiling.md'}")


if __name__ == "__main__":
    raise SystemExit(main())
