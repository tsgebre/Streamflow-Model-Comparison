# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Evaluation-machinery tests (T-015): hand-computed metric values, the A18
window→day mapping property against the real cache, and the §(l) gate ordering
pinned structurally via injected stubs (no shell, no git, no model needed).

The dirty-tree check cannot be exercised against a live git repo from a
shell-less session; `assert_clean_tree` is therefore a pure function tested on
porcelain strings here, and the live wiring (`git_porcelain` -> that function)
is one line, pinned by the gate-ordering test below.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import evaluate_test
import metrics
from data import pipeline

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def bundle():
    return pipeline.load()


# --------------------------------------------------------------------------- #
# 1. Predictive metrics, hand-computed
# --------------------------------------------------------------------------- #


def test_nse_hand_values():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.nse(obs, obs) == 1.0
    assert metrics.nse(obs, np.full(4, obs.mean())) == 0.0
    # SSE = 4·0.25 = 1; denom = 5 -> NSE = 0.8
    assert metrics.nse(obs, obs + 0.5) == pytest.approx(1.0 - 1.0 / 5.0)


def test_kge_perfect_and_components():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    k = metrics.kge(obs, obs)
    assert k["kge"] == pytest.approx(1.0)
    assert (k["r"], k["alpha"], k["beta"]) == pytest.approx((1.0, 1.0, 1.0))
    # Doubling the series: r = 1, alpha = 2, beta = 2 -> KGE = 1 - sqrt(2)
    k2 = metrics.kge(obs, 2.0 * obs)
    assert k2["r"] == pytest.approx(1.0)
    assert k2["alpha"] == pytest.approx(2.0)
    assert k2["beta"] == pytest.approx(2.0)
    assert k2["kge"] == pytest.approx(1.0 - np.sqrt(2.0))


def test_kge_defined_flag_on_a_normal_series():
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert metrics.kge(obs, obs)["kge_defined"] is True


def test_kge_constant_simulation_is_nan_not_an_error():
    """A20: a constant simulation (the `persistence` fallback under full
    masking) leaves r and alpha genuinely undefined. They are reported NaN;
    beta stays defined; the unit is flagged rather than dropped or invented."""
    obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])   # mean 3.0
    sim = np.full(5, 6.0)                        # constant -> sigma_sim = 0
    k = metrics.kge(obs, sim)
    assert k["kge_defined"] is False
    assert np.isnan(k["kge"]) and np.isnan(k["r"]) and np.isnan(k["alpha"])
    # beta = mean(sim)/mean(obs) = 6.0/3.0 = 2.0, hand-computed and still real
    assert k["beta"] == pytest.approx(2.0)


def test_kge_constant_simulation_at_realistic_length_is_caught():
    """A20 regression: `std() == 0` is NOT a reliable constant-series test.
    At the A18 test length numpy's two-pass std leaves ~4e-16 of rounding
    noise, which an exact test lets through as r ~ 1e-16 — noise printed as a
    measurement. This is the exact shape of the unit that crashed item 7."""
    rng = np.random.default_rng(0)
    obs = np.abs(rng.gamma(2.0, 1.2, 3652))
    sim = np.full(3652, obs[:2000].mean())
    assert sim.std() != 0.0            # the trap: not exactly zero
    k = metrics.kge(obs, sim)
    assert k["kge_defined"] is False
    assert np.isnan(k["r"]) and np.isnan(k["alpha"])
    assert k["beta"] == pytest.approx(float(sim.mean() / obs.mean()))


def test_kge_genuine_low_variance_series_stays_defined():
    """The degeneracy floor is scale-relative and must not swallow a real
    signal: a series varying by 1 part in 1e6 is small, not degenerate."""
    obs = np.linspace(1.0, 5.0, 500)
    sim = 3.0 + 3.0e-6 * np.sin(np.linspace(0.0, 20.0, 500))
    assert metrics.kge(obs, sim)["kge_defined"] is True


def test_kge_zero_variance_observations_still_raises():
    """The observed side is NOT symmetric with the simulated side: a flat
    observed series is a data pathology, so it stays a hard error (A20)."""
    obs = np.full(5, 2.0)
    sim = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError, match="zero variance"):
        metrics.kge(obs, sim)


def test_kge_zero_mean_observations_still_raises():
    obs = np.array([-1.0, 1.0, -2.0, 2.0])   # mean exactly 0, variance > 0
    with pytest.raises(ValueError, match="zero-mean"):
        metrics.kge(obs, obs)


def test_rmse_hand_value():
    obs = np.array([0.0, 0.0])
    sim = np.array([3.0, 4.0])
    assert metrics.rmse(obs, sim) == pytest.approx(np.sqrt(12.5))


def test_log_nse_uses_ln_q_plus_001_exactly():
    """A15: log-NSE must equal NSE on ln(Q+0.01) bit-for-bit, and must NOT
    equal the rejected ln(1+Q) variant on a low-flow-heavy series."""
    g = np.random.default_rng(3)
    obs = g.uniform(0.0, 0.5, 200)
    sim = np.clip(obs + g.normal(0, 0.05, 200), 0.0, None)
    want = metrics.nse(np.log(obs + 0.01), np.log(sim + 0.01))
    assert metrics.log_nse(obs, sim) == want
    other = metrics.nse(np.log1p(obs), np.log1p(sim))
    assert metrics.log_nse(obs, sim) != other


def test_metric_inputs_must_be_finite():
    with pytest.raises(ValueError, match="non-finite"):
        metrics.nse(np.array([1.0, np.nan]), np.array([1.0, 1.0]))


# --------------------------------------------------------------------------- #
# 2. Flood metrics
# --------------------------------------------------------------------------- #


def test_fhv_constructed_case():
    """100 days; top-2% by observation = the two largest obs days; sim is 10%
    high exactly there -> FHV = +10%."""
    obs = np.ones(100)
    obs[10], obs[70] = 50.0, 40.0
    sim = obs.copy()
    sim[10], sim[70] = 55.0, 44.0
    assert metrics.fhv(obs, sim) == pytest.approx(10.0)


def test_pod_far_constructed_case():
    thr = metrics.Threshold(5.0, "train")
    obs = np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
    sim = np.array([10.0, 10.0, 1.0, 10.0, 1.0, 1.0])  # 2 hits, 1 miss, 1 FA
    pf = metrics.pod_far(obs, sim, thr)
    assert pf["pod"] == pytest.approx(2 / 3)
    assert pf["far"] == pytest.approx(1 / 3)
    assert pf["n_events"] == 3


def test_pod_far_refuses_non_train_threshold():
    """The provenance assert (§j: thresholds from the train split only)."""
    with pytest.raises(ValueError, match="provenance 'test'"):
        metrics.pod_far(np.ones(4), np.ones(4),
                        metrics.Threshold(0.5, "test"))


def test_peak_timing_shifted_and_multi_year():
    n = 365
    wy = np.concatenate([np.full(n, 2001), np.full(n, 2002)])
    obs = np.zeros(2 * n)
    sim = np.zeros(2 * n)
    obs[100], sim[103] = 10.0, 10.0          # year 1: lag 3
    obs[n + 50], sim[n + 50] = 8.0, 8.0      # year 2: lag 0
    out = metrics.peak_timing_error(obs, sim, wy)
    assert out["mean_abs_lag_days"] == pytest.approx(1.5)
    assert out["n_years"] == 2
    assert out["peak_defined"] is True


def test_peak_timing_whole_series_degenerate_sim_is_nan_not_an_error():
    """A20 ruling 6: a constant `persistence` fallback has no peak. argmax's
    index-0 tie-break would otherwise print a fabricated lag against obs's
    real peak. Real-shaped water-year ids (10 full years, A18-length) so the
    min_days branch is not what's under test here."""
    n = 365
    wy = np.concatenate([np.full(n, 2001 + i) for i in range(10)])
    rng = np.random.default_rng(1)
    obs = np.abs(rng.gamma(2.0, 1.2, 10 * n))
    sim = np.full(10 * n, 3.7)
    out = metrics.peak_timing_error(obs, sim, wy)
    assert out["peak_defined"] is False
    assert np.isnan(out["mean_abs_lag_days"])
    assert out["n_years"] == 0 and out["years"] == []


def test_peak_timing_min_days_error_still_raises():
    """The `min_days` hard error (a data/window pathology) is unrelated to
    A20 ruling 6 and must be untouched: a series with only fragment years,
    non-degenerate, still raises rather than returning NaN silently."""
    wy = np.full(30, 2001)
    obs = np.zeros(30)
    sim = np.zeros(30)
    obs[5], sim[7] = 10.0, 10.0
    with pytest.raises(ValueError, match="min_days"):
        metrics.peak_timing_error(obs, sim, wy)


def test_peak_timing_excludes_partial_years():
    """A 30-day fragment with a huge spurious 'annual maximum' must not enter
    (min_days=360 default; escalated operationalization, T-015)."""
    n = 365
    wy = np.concatenate([np.full(n, 2001), np.full(n, 2002), np.full(30, 2003)])
    obs = np.zeros(2 * n + 30)
    sim = np.zeros(2 * n + 30)
    obs[100], sim[103] = 10.0, 10.0
    obs[n + 50], sim[n + 50] = 8.0, 8.0
    obs[2 * n + 5], sim[2 * n + 29] = 99.0, 99.0  # fragment, would add lag 24
    out = metrics.peak_timing_error(obs, sim, wy)
    assert out["n_years"] == 2
    assert out["mean_abs_lag_days"] == pytest.approx(1.5)


def test_water_year_ids():
    dates = np.array(["2000-09-30", "2000-10-01", "2001-09-30", "2001-10-01"],
                     dtype="datetime64[D]")
    assert metrics.water_year_ids(dates).tolist() == [2000, 2001, 2001, 2002]


# --------------------------------------------------------------------------- #
# 3. Physical consistency
# --------------------------------------------------------------------------- #


def test_recession_violation_rate_with_denominator():
    prcp = np.array([0.0, 0.0, 0.0, 5.0, 0.0])
    tmean = np.array([-5.0, -5.0, -5.0, -5.0, 5.0])
    sim = np.array([3.0, 2.0, 2.5, 9.0, 9.5])
    # Qualifying pairs: t=1 (fall, ok), t=2 (rise, violation). t=3 wet, t=4 warm.
    out = metrics.recession_violations(sim, prcp, tmean)
    assert out["n_qualifying"] == 2
    assert out["n_violations"] == 1
    assert out["rate"] == pytest.approx(0.5)
    none = metrics.recession_violations(sim, np.ones(5), tmean)
    assert none["n_qualifying"] == 0 and np.isnan(none["rate"])


def test_slope_and_auc_on_the_11_level_grid():
    p = np.round(np.arange(11) * 0.1, 1)
    v = 0.8 - 0.3 * p
    assert metrics.degradation_slope(p, v) == pytest.approx(-0.3)
    assert metrics.degradation_auc(p, v) == pytest.approx(0.8 - 0.15)
    with pytest.raises(ValueError, match="11-level"):
        metrics.degradation_slope(p[:5], v[:5])


# --------------------------------------------------------------------------- #
# 4. A18 mapping property on the real cache
# --------------------------------------------------------------------------- #


def test_a18_window_day_bijection(bundle):
    lo, hi = bundle["split_bounds"]["test"]
    table = bundle["windows"]["test"]
    n_days = (hi - lo + 1) - evaluate_test.FINAL_POS
    assert len(table) == 30 * 3383 == 101_490
    assert n_days == 3383
    starts = table[:, 1]
    # Every window's predicted day start+269 lies inside the test split, and
    # per basin the mapping start - lo covers 0..3382 exactly once.
    assert starts.min() == lo and starts.max() == hi - evaluate_test.FINAL_POS
    b0 = table[table[:, 0] == 0]
    cols = np.sort(b0[:, 1] - lo)
    assert np.array_equal(cols, np.arange(3383))


def test_a18_position_269_is_the_window_end(bundle):
    rows = np.arange(5)
    out = pipeline.extract_windows(bundle, "test", rows=rows)
    for i in range(5):
        b = int(out["basin_idx"][i])
        s = int(out["start_idx"][i])
        want = bundle["q"][b, s + evaluate_test.FINAL_POS]
        assert out["y"][i, evaluate_test.FINAL_POS] == np.float32(want)
    # position 269 is supervised (past the 90-day warm-up)
    assert out["y_valid"][:, evaluate_test.FINAL_POS].all()


# --------------------------------------------------------------------------- #
# 5. The §(l) gate
# --------------------------------------------------------------------------- #


def test_gate_refuses_without_confirm_final():
    with pytest.raises(SystemExit, match="confirm-final"):
        evaluate_test.run_gated(False, lambda: "c", lambda: "",
                                lambda c: 1, lambda c, r: None)


def test_gate_refuses_dirty_tree():
    assert evaluate_test.assert_clean_tree("") is None
    assert evaluate_test.assert_clean_tree("\n") is None
    with pytest.raises(SystemExit, match="dirty"):
        evaluate_test.assert_clean_tree(" M src/train.py\n")


def test_gate_orders_ledger_before_evaluation():
    """Structural ordering: flag -> head -> porcelain -> ledger -> evaluate."""
    calls = []
    evaluate_test.run_gated(
        True,
        lambda: calls.append("head") or "commit",
        lambda: calls.append("status") or "",
        lambda c: calls.append("ledger") or 7,
        lambda c, r: calls.append(f"evaluate:{c}:{r}"))
    assert calls == ["head", "status", "ledger", "evaluate:commit:7"]


def test_ledger_row_format_and_counting():
    row = evaluate_test.format_ledger_row(
        3, "2026-08-01T00:00:00Z", "abcdef0123456789", "1234567890abcdef",
        "7 systems", "20 conditions", "why")
    assert row.startswith("| 3 | 2026-08-01T00:00:00Z | abcdef012345 | "
                          "1234567890ab |")
    header = "| # | UTC timestamp | git commit | hash | set | levels | reason |"
    sep = "|---|---|---|---|---|---|---|"
    assert evaluate_test.count_ledger_rows("\n".join([header, sep])) == 0
    assert evaluate_test.count_ledger_rows("\n".join([header, sep, row])) == 1


def test_conditions_grid_is_the_preregistered_20():
    conds = evaluate_test.conditions()
    assert len(conds) == 56  # 2 shared endpoints + 9 levels x 2 patterns x 3 seeds
    distinct = {(pat if pat != "shared" else "shared", p) for pat, p, _ in conds}
    assert len(distinct) == 20
    for pat, p, ms in conds:
        if p in (0.0, 1.0):
            assert pat == "shared" and ms is None
        else:
            assert ms in (1000, 1001, 1002)


def test_parse_lstm_c_lambdas():
    good = ("| `lstm_c` | 0 | 0.1 | 0.01 | 7 | 12 | 0.5 |\n"
            "| `lstm_c` | 1 | 0.1 | 0.01 | 8 | 13 | 0.5 |\n")
    assert evaluate_test.parse_lstm_c_lambdas(good) == (0.1, 0.01)
    with pytest.raises(SystemExit, match="exactly one"):
        evaluate_test.parse_lstm_c_lambdas(good +
                                           "| `lstm_c` | 2 | 1 | 0 | 9 | 14 | 0.4 |\n")
    with pytest.raises(SystemExit, match="exactly one"):
        evaluate_test.parse_lstm_c_lambdas("no rows here")


# --------------------------------------------------------------------------- #
# 6. Import purity and test-split containment
# --------------------------------------------------------------------------- #


def test_metrics_module_is_import_pure():
    """No torch/pipeline IMPORTS. Checks actual import statements, not prose --
    the module's own docstring says 'no pipeline imports', which would trip a
    bare substring check on 'pipeline'."""
    src = (SRC / "metrics.py").read_text()
    assert "import torch" not in src
    assert not re.search(r"^\s*(import pipeline|from .*pipeline)", src, re.M)
    assert not hasattr(metrics, "torch")
    assert not hasattr(metrics, "pipeline")


def test_only_evaluate_test_requests_test_windows():
    """Containment: among the T-014/T-015 modules, the literal test-split
    request appears only in evaluate_test.py; train-side code goes through
    safe_extract, which refuses it."""
    offenders = []
    for name in ("train.py", "run_grid.py", "compute_validation_stats.py",
                 "metrics.py"):
        text = (SRC / name).read_text()
        if 'extract_windows(bundle, "test"' in text.replace("\n    ", " "):
            offenders.append(name)
        if '"test", rows=' in text:
            offenders.append(name)
    assert offenders == []
    assert 'bundle, "test", rows=rows' in (SRC / "evaluate_test.py").read_text()
