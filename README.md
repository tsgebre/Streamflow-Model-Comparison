# Streamflow Model Comparison Code

Research pipeline for comparing mass-conserving hybrid vs. masking-augmented LSTM streamflow models across 30 perennial basins. This code produces all numbers in the manuscript: basin selection, preprocessing, model training, gauge-masking evaluation, and structural guarantee tests.

## Directory layout

```
src/            pipeline source code
  data/         CAMELS loading, masking, normalization, PET, pipeline
  models/       LSTM, hybrid mass-conserving, climatology, persistence
  train.py      single-run training driver
  evaluate_test.py   gated test-split evaluation (ledger-controlled)
  analyze_results.py  contrast computation, sign tests, bootstrap
  select_basins.py    deterministic basin selection (30 basins)
  data_audit.py       dataset audit (inventory, area, zero-flow)
  descriptive_metrics.py  KGE/RMSE/log-NSE/flood metrics
  losses.py     NSE loss with mass-balance / recession penalties
  metrics.py    shared metric helpers
  profile_models.py   wall-clock / memory profiling
  run_grid.py   multi-run grid launcher
tests/          structural guarantee tests (232 tests)
tools/          reproduce_units.py, verify_assembly.py
```

## Research workflow

Run in order:

**1. Audit the data** — inventory, area agreement across sources, zero-flow fraction:
```
python3 -m src.data_audit
```

**2. Select basins** — deterministic, no randomness; produces the 30-basin study set:
```
python3 -m src.select_basins
```

**3. Train systems** — 7 systems × 3 seeds, per-epoch checkpointing, early stopping at patience 5:
```
python3 -m src.train --system lstm_a2 --seed 0
# repeat for: lstm_f, lstm_a, lstm_c, hybrid_b (each seed 0, 1, 2)
python3 -m src.train --system lstm_c --seed 0 --lambda-mb 0.01 --lambda-rec 0.01
```

**4. Evaluate on test split** — ledger-gated; one evaluation per frozen configuration:
```
python3 -m src.evaluate_test --system lstm_a2 --seed 0 --confirm-final
```

**5. Analyze contrasts** — Hodges–Lehmann, sign tests over spatial blocks, block bootstrap CIs:
```
python3 -m src.analyze_results
```

**6. Run structural guarantee tests** — every structural claim (mass conservation, no observation-to-output gradient at gauge failure, determinism) is demonstrated to fail under an injected defect:
```
pytest tests/
```

## Outputs

All generated under `results/` and `runs/` (gitignored):
- `results/basins_selected.json` — the 30 study basins + provenance
- `results/test_metrics.json` — per-basin test NSE per system/seed/masking level
- `results/analysis.json` — contrasts, sign tests, bootstrap confidence intervals
- `runs/<system>_seed<N>/` — per-run checkpoints (`best.pt`) and `run.json` log

## Data

This repository does **not** include CAMELS-US (~14 GB). Download it and place it at:

```
<repo-root>/data/camels_us/basin_dataset_public_v1p2/
```

Required subdirectories: `usgs_streamflow/`, `basin_mean_forcing/daymet/`.

## Requirements

Python 3.10+: numpy, scipy, pandas, torch, matplotlib, pytest

```
pip install numpy scipy pandas torch matplotlib pytest
```

## License

MIT — see LICENSE.
