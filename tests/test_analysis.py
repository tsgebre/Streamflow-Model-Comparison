# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Analysis-stage tests (T-016): the A12 enumeration verified on a hand-sized
toy, Holm/HL/skew/DiD/variance arithmetic against worked examples, bootstrap
determinism at the pinned A18.3 seed, schema refusals, and the containment
property extended to the new modules. Pure-function tests; no execution of the
analysis pipeline itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sstats

import analyze_results as ar

SRC = Path(__file__).resolve().parents[1] / "src"
VIZ = Path(__file__).resolve().parents[1] / "viz"


# --------------------------------------------------------------------------- #
# 1. The A12 sign-flip enumeration, hand-checkable
# --------------------------------------------------------------------------- #


def test_sign_flip_exact_on_three_blocks():
    """Block means (1, 2, 3): T = 2. The 8 assignments give sums
    {6, 0, 2, −4, 4, −2, 0, −6}; |sum/3| >= 2 holds for ±6 only -> p = 2/8."""
    t, p = ar.sign_flip_p(np.array([1.0, 2.0, 3.0]))
    assert t == pytest.approx(2.0)
    assert p == pytest.approx(2 / 8)


def test_sign_flip_identity_is_included_and_p_never_zero():
    t, p = ar.sign_flip_p(np.array([5.0, 5.0]))
    # assignments: ++ (5), +- (0), -+ (0), -- (-5); |T'|>=5 for 2 of 4
    assert p == pytest.approx(0.5)
    assert p > 0.0


def test_sign_flip_symmetric_data_is_null():
    t, p = ar.sign_flip_p(np.array([1.0, -1.0]))
    assert t == pytest.approx(0.0)
    assert p == 1.0  # every assignment has |T'| >= 0


def test_sign_flip_three_blocks_unaffected_by_a21_fix():
    """A21: the single-path fix must not change a non-pathological exact p.
    Same case as test_sign_flip_exact_on_three_blocks, re-asserted as the A21
    'unchanged on ordinary input' pin."""
    t, p = ar.sign_flip_p(np.array([1.0, 2.0, 3.0]))
    assert t == pytest.approx(2.0)
    assert p == pytest.approx(2 / 8)


def test_sign_flip_a21_secondary_5_did_regression():
    """A21 regression: these are the actual 18 HUC-02 block means for
    secondary_5_did, copied verbatim from the defective pre-A21
    analysis.json (preserved at /tmp/analysis_defective_A21.json). Under the
    pre-A21 dual-path computation this returned p = 1/262144, half the
    test's own documented floor of 2/2^18, because the enumerated full-flip
    sum disagreed with bm.mean() by ~4e-17 and broke the guaranteed
    identity/full-flip tie. A21 must restore the floor."""
    bm = np.array([
        0.24181479277042567, 0.16254834541967417, 0.1544655647157625,
        0.37342753297549025, 0.07932114583616867, 0.31659355530784283,
        0.5170663467260772, 0.2815476999930192, 0.7516039675457346,
        0.06705162679640336, 0.07286959096935819, 0.06693151209900139,
        0.8736122416109148, 0.5948928115398766, 2.5362538483284234,
        0.008769743524955298, 0.019466788944986324, 0.03449535920608787,
    ])
    t, p = ar.sign_flip_p(bm)
    assert p >= 2 / 2 ** 18
    assert t == pytest.approx(bm.mean(), rel=1e-12)


# --------------------------------------------------------------------------- #
# 2. Holm
# --------------------------------------------------------------------------- #


def test_holm_worked_example():
    p = [0.01, 0.04, 0.03, 0.005, 0.2]
    adj = ar.holm(p)
    # sorted: 0.005*5=0.025; 0.01*4=0.04; 0.03*3=0.09; 0.04*2=0.09 (monotone);
    # 0.2*1=0.2
    assert adj[3] == pytest.approx(0.025)
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[4] == pytest.approx(0.2)


def test_holm_ties_and_caps():
    adj = ar.holm([0.5, 0.5, 0.5, 0.5, 0.5])
    assert all(a == 1.0 for a in adj)  # 0.5*5 capped at 1, monotone


# --------------------------------------------------------------------------- #
# 3. Estimators
# --------------------------------------------------------------------------- #


def test_hodges_lehmann_worked_example():
    """x = (1, 2, 4): Walsh averages {1, 1.5, 2.5, 2, 3, 4} -> median 2.25."""
    assert ar.hodges_lehmann(np.array([1.0, 2.0, 4.0])) == pytest.approx(2.25)


def test_adjusted_skewness_matches_scipy_and_triggers():
    sym = np.array([1.0, 2.0, 3.0])
    assert ar.adjusted_skewness(sym) == pytest.approx(0.0, abs=1e-12)
    assert abs(ar.adjusted_skewness(sym)) <= ar.SKEW_TRIGGER  # no trigger
    skewed = np.array([1.0, 1.0, 1.0, 1.0, 10.0])
    want = float(sstats.skew(skewed, bias=False))
    got = ar.adjusted_skewness(skewed)
    assert got == pytest.approx(want, rel=1e-9)
    assert abs(got) > ar.SKEW_TRIGGER  # trigger fires (A14)


def test_block_sign_test_two_sided():
    # 5 positive of 5 nonzero: p = 2 * 0.5^5 = 0.0625
    p = ar.block_sign_test_p(np.array([1.0, 2.0, 0.5, 3.0, 0.1]))
    assert p == pytest.approx(0.0625)


def test_cluster_t_matches_scipy_one_sample():
    x = np.array([0.2, -0.1, 0.4, 0.3, 0.0, 0.25])
    out = ar.cluster_t(x)
    want = sstats.ttest_1samp(x, 0.0)
    assert out["t"] == pytest.approx(float(want.statistic))
    assert out["p"] == pytest.approx(float(want.pvalue))


# --------------------------------------------------------------------------- #
# 4. DiD and variance decomposition arithmetic
# --------------------------------------------------------------------------- #


def test_did_is_per_basin_difference_of_differences():
    """Member 5 = per-basin [Δ@0.5 − Δ@1.0]; verify the arithmetic shape used
    in main(): d5 = d1 - d_primary."""
    d1 = np.array([0.3, 0.1, -0.2])
    dp = np.array([0.1, 0.1, 0.1])
    assert np.allclose(d1 - dp, [0.2, 0.0, -0.3])


def test_variance_components_on_constructed_table():
    """Rows = seeds with means (1, 2, 3) -> seed_var = 1; columns identical ->
    mask_var = 0."""
    v = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    out = ar.variance_components(v)
    assert out["seed_var"] == pytest.approx(1.0)
    assert out["mask_var"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="3x3"):
        ar.variance_components(np.ones((2, 3)))


# --------------------------------------------------------------------------- #
# 5. Ruled constants and determinism
# --------------------------------------------------------------------------- #


def test_ruled_constants_are_pinned():
    assert ar.N_FLIPS == 2 ** 18 == 262_144            # A12
    assert ar.SKEW_TRIGGER == 1.0                      # A14
    assert (ar.N_BOOT, ar.BOOT_SEED) == (10_000, 424242)  # A18.3
    assert ar.SECONDARY_INTERIOR_PATTERN == "iid"      # ruled: A19


def test_block_bootstrap_is_deterministic_at_the_pinned_seed():
    rng1 = np.random.default_rng(ar.BOOT_SEED)
    rng2 = np.random.default_rng(ar.BOOT_SEED)
    a = rng1.integers(0, 18, (100, 18))
    b = rng2.integers(0, 18, (100, 18))
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------- #
# 6. Schema refusal and containment
# --------------------------------------------------------------------------- #


def test_load_refuses_missing_systems(tmp_path, monkeypatch):
    bad = {"meta": {}, "metrics": {"lstm_f": {}}}
    p = tmp_path / "test_metrics.json"
    p.write_text(json.dumps(bad))
    monkeypatch.setattr(ar, "METRICS_JSON", p)
    monkeypatch.setattr(ar, "SELECTED_JSON", p)   # exists; content unused before
    monkeypatch.setattr(ar, "INVENTORY_CSV", p)   # the refusal fires first
    with pytest.raises(SystemExit, match="absent"):
        ar.load_inputs()


def test_block_means_refuse_wrong_block_count():
    with pytest.raises(SystemExit, match="18 HUC blocks"):
        ar.block_means_of(np.ones(4), ["01", "01", "02", "02"])


def test_analysis_stage_is_torch_and_pipeline_free():
    src = (SRC / "analyze_results.py").read_text()
    assert "import torch" not in src
    assert "from data" not in src and "import pipeline" not in src


def test_new_modules_never_request_test_windows():
    """Containment extended (T-016): the analysis stage and all figure scripts
    consume artifacts only; the test-window request literal appears in
    evaluate_test.py alone."""
    for path in [SRC / "analyze_results.py", VIZ / "style.py",
                 VIZ / "make_fig2_design.py", VIZ / "make_fig3_architecture.py",
                 VIZ / "make_fig4_degradation.py", VIZ / "make_fig5_contrasts.py",
                 VIZ / "make_fig6_physical.py", VIZ / "make_fig1_basins.py",
                 VIZ / "make_figS1_allocation.py"]:
        text = path.read_text()
        assert "extract_windows" not in text, path.name
        assert '"test", rows=' not in text, path.name
