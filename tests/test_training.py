# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Training-tooling smoke tests (T-014). Pure-function tests only: no cache, no
bundle, no model construction, no training — they pin the deterministic and
structural properties of src/train.py and src/run_grid.py so the grid's
correctness does not rest on a 6-hour run behaving as hoped.
"""

from __future__ import annotations

import numpy as np
import pytest

import run_grid
import train


# --------------------------------------------------------------------------- #
# 1. Deterministic per-epoch window sampling
# --------------------------------------------------------------------------- #


def test_epoch_row_sampling_is_deterministic_per_seed_and_epoch():
    a = train.sample_epoch_rows(156_270, train.epoch_rng(0, 0))
    b = train.sample_epoch_rows(156_270, train.epoch_rng(0, 0))
    assert np.array_equal(a, b), "same (seed, epoch) must give identical rows"
    c = train.sample_epoch_rows(156_270, train.epoch_rng(0, 1))
    d = train.sample_epoch_rows(156_270, train.epoch_rng(1, 0))
    assert not np.array_equal(a, c), "epoch must change the draw"
    assert not np.array_equal(a, d), "seed must change the draw"


def test_epoch_rows_respect_the_budget_without_replacement():
    rows = train.sample_epoch_rows(156_270, train.epoch_rng(0, 0))
    # <= 40,000, truncated to whole batches: 156 x 256 = 39,936 (the profiled
    # budget), sampled without replacement.
    assert len(rows) == (train.WINDOWS_PER_EPOCH // train.BATCH) * train.BATCH
    assert len(rows) == 39_936
    assert len(np.unique(rows)) == len(rows)
    # A table smaller than the budget: all of it, whole batches only.
    small = train.sample_epoch_rows(1000, train.epoch_rng(0, 0))
    assert len(small) == (1000 // train.BATCH) * train.BATCH


# --------------------------------------------------------------------------- #
# 2. Early stopping (A17: strict improvement, patience 5, best restored)
# --------------------------------------------------------------------------- #


def test_early_stopper_stops_after_patience_without_improvement():
    es = train.EarlyStopper(patience=5)
    stops = [es.update(s) for s in (1.0, 0.9, 0.9, 0.9, 0.9, 0.9)]
    assert stops == [False, False, False, False, False, True]
    assert es.best_epoch == 0
    assert es.best_score == 1.0


def test_early_stopper_patience_boundary_reset():
    """An improvement on exactly the 5th stale epoch resets the counter."""
    es = train.EarlyStopper(patience=5)
    seq = (1.0, 0.9, 0.9, 0.9, 0.9, 1.1, 0.8, 0.8, 0.8, 0.8, 0.8)
    stops = [es.update(s) for s in seq]
    # 4 stale epochs, then improvement at index 5 (no stop), then 5 stale -> stop.
    assert stops[:6] == [False] * 6
    assert stops[6:] == [False, False, False, False, True]
    assert es.best_epoch == 5
    assert es.best_score == 1.1


def test_early_stopper_tie_is_not_an_improvement():
    es = train.EarlyStopper(patience=2)
    assert [es.update(s) for s in (0.5, 0.5, 0.5)] == [False, False, True]
    assert es.best_epoch == 0


# --------------------------------------------------------------------------- #
# 3. λ-argument validation (A16 scoping)
# --------------------------------------------------------------------------- #


def test_lstm_c_requires_both_lambdas():
    assert train.validate_lambda_args("lstm_c", 0.1, 0.01) == (0.1, 0.01)
    with pytest.raises(ValueError, match="requires --lambda-mb"):
        train.validate_lambda_args("lstm_c", None, None)
    with pytest.raises(ValueError, match="requires --lambda-mb"):
        train.validate_lambda_args("lstm_c", 0.1, None)


@pytest.mark.parametrize("system", ["lstm_f", "lstm_a", "lstm_a2", "hybrid_b"])
def test_non_penalty_systems_reject_lambdas(system):
    assert train.validate_lambda_args(system, None, None) == (0.0, 0.0)
    with pytest.raises(ValueError, match="takes no λ arguments"):
        train.validate_lambda_args(system, 0.1, None)
    with pytest.raises(ValueError, match="takes no λ arguments"):
        train.validate_lambda_args(system, None, 0.0)


def test_unknown_system_rejected():
    with pytest.raises(ValueError, match="unknown system"):
        train.validate_lambda_args("hybrid_a", None, None)


# --------------------------------------------------------------------------- #
# 4. The test split is structurally unreachable from training code
# --------------------------------------------------------------------------- #


def test_requesting_test_windows_fails_before_touching_data():
    """The §(l) guard: a deliberate request for test windows raises BEFORE the
    bundle is accessed (bundle=None would explode on attribute access if the
    guard were ordered wrong — the raise proves the guard fires first)."""
    with pytest.raises(RuntimeError, match="test split requested"):
        train.safe_extract(None, "test")
    with pytest.raises(ValueError, match="unknown split"):
        train.safe_extract(None, "future")


# --------------------------------------------------------------------------- #
# 5. A16 winner selection and tie-break
# --------------------------------------------------------------------------- #


def _e(mb, rec, score):
    return {"lambda_mb": mb, "lambda_rec": rec, "best_val_nse": score}


def test_winner_is_argmax_when_scores_differ():
    entries = [_e(0.0, 0.0, 0.70), _e(0.1, 0.0, 0.72), _e(1.0, 0.0, 0.71)]
    w = run_grid.select_winner(entries)
    assert (w["lambda_mb"], w["lambda_rec"]) == (0.1, 0.0)


def test_exact_tie_prefers_larger_lambda_sum_then_larger_mb():
    # Bit-equal scores; sums differ -> larger sum wins.
    entries = [_e(0.0, 0.0, 0.70), _e(0.1, 0.01, 0.70)]
    w = run_grid.select_winner(entries)
    assert (w["lambda_mb"], w["lambda_rec"]) == (0.1, 0.01)
    # Bit-equal scores AND sums -> larger lambda_mb wins.
    entries = [_e(0.01, 0.1, 0.70), _e(0.1, 0.01, 0.70)]
    w = run_grid.select_winner(entries)
    assert (w["lambda_mb"], w["lambda_rec"]) == (0.1, 0.01)


def test_near_tie_is_not_a_tie():
    """The tie-break applies to bit-equal scalars ONLY; any real difference,
    however small, decides on score."""
    entries = [_e(1.0, 1.0, 0.70), _e(0.0, 0.0, 0.70 + 1e-12)]
    w = run_grid.select_winner(entries)
    assert (w["lambda_mb"], w["lambda_rec"]) == (0.0, 0.0)


def test_empty_sweep_rejected():
    with pytest.raises(ValueError, match="no sweep entries"):
        run_grid.select_winner([])


# --------------------------------------------------------------------------- #
# 6. Launch gate and run-directory naming
# --------------------------------------------------------------------------- #


def test_gate_requires_explicit_pass():
    assert run_grid.gate_passed("... **GATE: PASS.** The 15-run grid ...")
    assert not run_grid.gate_passed("... **GATE: STOP.** Projection exceeds ...")
    assert not run_grid.gate_passed("no verdict here")


def test_run_dir_names_encode_lambdas_only_for_lstm_c():
    assert train.run_dir_name("lstm_a2", 1, 0.0, 0.0) == "lstm_a2_seed1"
    assert train.run_dir_name("hybrid_b", 2, 0.0, 0.0) == "hybrid_b_seed2"
    assert (train.run_dir_name("lstm_c", 0, 0.1, 0.01)
            == "lstm_c_seed0_mb0.1_rec0.01")
    # :g formatting is stable for the A16 grid values (resume depends on it).
    assert (train.run_dir_name("lstm_c", 2, 1.0, 0.0)
            == "lstm_c_seed2_mb1_rec0")
