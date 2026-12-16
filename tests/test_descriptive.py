# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Descriptive-metrics module tests (R1-005/D-1): schema, determinism, and
the A20.4 undefined-count accounting, on small synthetic fixtures for speed
(no full 189-cell/10,000-draw recompute here -- that determinism claim is
evidenced directly in docs/review_phase1/D1_report.md via sha256 across two
real runs). Also pins the schema of the COMMITTED results/descriptive_metrics.json
artifact so it cannot silently drift from what this module actually produces.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import descriptive_metrics as dm
import analyze_results as ar

SRC = Path(__file__).resolve().parents[1] / "src"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _unit(**overrides):
    base = {"kge": 0.5, "kge_defined": True,
            "peak_timing": {"mean_abs_lag_days": 3.0, "peak_defined": True},
            "pod95": 0.8, "far95": 0.1}
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# 1. per_basin_aggregate / summarize_cell on hand-built fixtures
# --------------------------------------------------------------------------- #


def test_per_basin_aggregate_all_defined():
    gauges = ["g1", "g2"]
    units = [
        {"g1": _unit(kge=0.4), "g2": _unit(kge=0.6)},
        {"g1": _unit(kge=0.6), "g2": _unit(kge=0.8)},
    ]
    vals, n_undef, n_total = dm.per_basin_aggregate(units, gauges, "kge", "kge_defined")
    assert vals == pytest.approx([0.5, 0.7])
    assert n_undef.tolist() == [0, 0]
    assert n_total.tolist() == [2, 2]


def test_per_basin_aggregate_partial_undefined_averages_only_defined():
    gauges = ["g1"]
    units = [
        {"g1": _unit(kge=0.4, kge_defined=True)},
        {"g1": _unit(kge=float("nan"), kge_defined=False)},
    ]
    vals, n_undef, n_total = dm.per_basin_aggregate(units, gauges, "kge", "kge_defined")
    assert vals[0] == pytest.approx(0.4)
    assert n_undef.tolist() == [1]
    assert n_total.tolist() == [2]


def test_per_basin_aggregate_all_undefined_is_nan():
    gauges = ["g1"]
    units = [{"g1": _unit(kge=float("nan"), kge_defined=False)}]
    vals, n_undef, n_total = dm.per_basin_aggregate(units, gauges, "kge", "kge_defined")
    assert math.isnan(vals[0])
    assert n_undef.tolist() == [1]


def test_per_basin_aggregate_flag_value_mismatch_raises():
    """The live A20 flag/NaN consistency assertion must fire on a corrupted
    record (flag says defined, value is NaN -- or vice versa)."""
    gauges = ["g1"]
    bad_units = [{"g1": _unit(kge=float("nan"), kge_defined=True)}]  # inconsistent
    with pytest.raises(AssertionError, match="A20 flag/value mismatch"):
        dm.per_basin_aggregate(bad_units, gauges, "kge", "kge_defined")


def test_per_basin_aggregate_nested_path():
    gauges = ["g1"]
    units = [{"g1": _unit(peak_timing={"mean_abs_lag_days": 5.0, "peak_defined": True})}]
    vals, n_undef, n_total = dm.per_basin_aggregate(
        units, gauges, ("peak_timing", "mean_abs_lag_days"),
        ("peak_timing", "peak_defined"))
    assert vals[0] == pytest.approx(5.0)


def test_per_basin_aggregate_no_flag_uses_value_nan_directly():
    """POD/FAR carry no stored defined-flag; undefined-ness is read off the
    stored value's own NaN-ness."""
    gauges = ["g1", "g2"]
    units = [{"g1": _unit(far95=float("nan")), "g2": _unit(far95=0.2)}]
    vals, n_undef, n_total = dm.per_basin_aggregate(units, gauges, "far95", None)
    assert math.isnan(vals[0])
    assert vals[1] == pytest.approx(0.2)
    assert n_undef.tolist() == [1, 0]


# --------------------------------------------------------------------------- #
# 2. summarize_cell: undefined-cell reporting never fabricates a number
# --------------------------------------------------------------------------- #


def _tiny_blocks():
    """3 basins in 2 HUC blocks -- small enough to hand-verify."""
    gauges = ["g1", "g2", "g3"]
    huc_order = ["01", "02"]
    blocks = {"01": [0, 1], "02": [2]}
    return gauges, huc_order, blocks


def test_summarize_cell_reports_undefined_with_exact_count_never_a_number():
    gauges, huc_order, blocks = _tiny_blocks()
    units = [{g: _unit(kge=float("nan"), kge_defined=False) for g in gauges}]
    rng = np.random.default_rng(1)
    cell = dm.summarize_cell(units, gauges, "kge", "kge_defined", huc_order,
                             blocks, rng, n_boot=50)
    assert cell["undefined"] is True
    assert cell["median"] is None and cell["ci_lo"] is None and cell["ci_hi"] is None
    assert cell["n_basins_with_data"] == 0
    assert cell["n_undefined_units"] == 3
    assert cell["n_total_units"] == 3


def test_summarize_cell_defined_case_has_median_within_ci():
    gauges, huc_order, blocks = _tiny_blocks()
    units = [{"g1": _unit(kge=0.3), "g2": _unit(kge=0.5), "g3": _unit(kge=0.9)}]
    rng = np.random.default_rng(2)
    cell = dm.summarize_cell(units, gauges, "kge", "kge_defined", huc_order,
                             blocks, rng, n_boot=200)
    assert cell["undefined"] is False
    assert cell["ci_lo"] <= cell["median"] <= cell["ci_hi"]
    assert cell["n_undefined_units"] == 0
    assert cell["n_basins_with_data"] == 3


# --------------------------------------------------------------------------- #
# 3. huc_blocks mirrors analyze_results.py's own construction (no divergence)
# --------------------------------------------------------------------------- #


def test_huc_blocks_matches_analyze_results_construction():
    sel = {"basins": [{"gauge_id": f"g{i}", "huc": h} for i, h in
                      enumerate(["01"] * 2 + ["02"] * 1)]}
    import unittest.mock as mock
    with mock.patch.object(dm.ar, "N_BLOCKS", 2):
        gauges, hucs, huc_order, blocks = dm.huc_blocks(sel)
    assert gauges == ["g0", "g1", "g2"]
    assert huc_order == ["01", "02"]
    assert blocks == {"01": [0, 1], "02": [2]}


def test_huc_blocks_refuses_wrong_block_count():
    sel = {"basins": [{"gauge_id": "g0", "huc": "01"}]}
    with pytest.raises(SystemExit):
        dm.huc_blocks(sel)  # only 1 block, ar.N_BLOCKS == 18


def test_constants_imported_not_redeclared_from_analyze_results():
    assert dm.ar.N_BLOCKS == ar.N_BLOCKS == 18
    assert dm.ar.N_BOOT == ar.N_BOOT == 10_000
    assert dm.ar.BOOT_SEED == ar.BOOT_SEED == 424242


# --------------------------------------------------------------------------- #
# 4. Determinism on a small synthetic instance (full-scale determinism is
#    evidenced directly, via sha256 across two real runs, in D1_report.md)
# --------------------------------------------------------------------------- #


def test_bootstrap_deterministic_at_pinned_seed_small_scale():
    gauges, huc_order, blocks = _tiny_blocks()
    units = [{"g1": _unit(kge=0.3), "g2": _unit(kge=0.5), "g3": _unit(kge=0.9)}]
    rng1 = np.random.default_rng(ar.BOOT_SEED)
    rng2 = np.random.default_rng(ar.BOOT_SEED)
    c1 = dm.summarize_cell(units, gauges, "kge", "kge_defined", huc_order,
                           blocks, rng1, n_boot=500)
    c2 = dm.summarize_cell(units, gauges, "kge", "kge_defined", huc_order,
                           blocks, rng2, n_boot=500)
    assert c1 == c2


# --------------------------------------------------------------------------- #
# 5. Discipline: DESCRIPTIVE banner present; no banned inferential language
# --------------------------------------------------------------------------- #


BANNED_PHRASES = ("excludes zero", "excluding zero", "significant", "outperform",
                  "better than", "worse than", "superior", "beats ")


def test_descriptive_banner_present_and_no_banned_language():
    """The banner is a disclaimer ('no exclusion-of-zero reading, no ranking
    by CI overlap') -- it names what it forbids, so 'ranking'/'ranked' are
    expected inside it. What must never appear is a positive claim using
    those banned phrases; the disclaimer itself is checked for those
    separately below."""
    assert "DESCRIPTIVE" in dm.DESCRIPTIVE_BANNER
    text = dm.DESCRIPTIVE_BANNER.lower()
    for phrase in BANNED_PHRASES:
        assert phrase not in text, phrase
    assert "exclusion-of-zero reading" in text
    assert "ranking of systems" in text


def test_module_never_touches_torch_or_pipeline():
    """Same containment discipline as analyze_results.py: this module reads
    already-produced JSON artifacts only."""
    text = (SRC / "descriptive_metrics.py").read_text()
    assert "import torch" not in text
    assert "from data" not in text and "import pipeline" not in text
    assert "extract_windows" not in text
    assert '"test", rows=' not in text


def test_module_does_not_write_analysis_json_or_test_summary():
    text = (SRC / "descriptive_metrics.py").read_text()
    assert 'RESULTS / "analysis.json"' not in text
    assert 'RESULTS / "test_summary.md"' not in text
    assert 'OUT_JSON = RESULTS / "descriptive_metrics.json"' in text


def test_committed_md_table_rows_have_no_banned_inferential_language():
    """Unlike the banner (which NAMES what it forbids), the actual per-metric
    table rows must never contain inferential/ranking language."""
    p = RESULTS / "descriptive_metrics.md"
    if not p.exists():
        pytest.skip("results/descriptive_metrics.md not yet generated")
    lines = p.read_text().splitlines()
    table_lines = [l for l in lines if l.startswith("| `")]  # data rows only
    assert table_lines, "no data rows found"
    for line in table_lines:
        low = line.lower()
        for phrase in BANNED_PHRASES:
            assert phrase not in low, (phrase, line)


# --------------------------------------------------------------------------- #
# 6. Schema of the committed artifact (pinned; catches silent drift)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def committed_artifact():
    p = RESULTS / "descriptive_metrics.json"
    if not p.exists():
        pytest.skip("results/descriptive_metrics.json not yet generated")
    return json.loads(p.read_text())


def test_committed_artifact_top_level_schema(committed_artifact):
    out = committed_artifact
    assert set(out.keys()) == {"meta", "metrics", "hybrid_b_assim_flux_mm"}
    assert out["meta"]["label"] == "DESCRIPTIVE"
    assert out["meta"]["n_boot"] == 10_000
    assert out["meta"]["boot_seed"] == 424242
    assert out["meta"]["n_blocks"] == 18
    assert out["meta"]["p_levels"] == [0.0, 0.5, 1.0]


def test_committed_artifact_covers_all_systems_and_p_levels(committed_artifact):
    metrics = committed_artifact["metrics"]
    assert set(metrics.keys()) == set(ar.ALL_SYSTEMS)
    expected_keys = {"kge", "rmse", "log_nse", "peak_timing_mean_abs_lag_days",
                     "fhv", "pod95", "far95", "pod99", "far99"}
    for system in ar.ALL_SYSTEMS:
        assert set(metrics[system].keys()) == {"0.0", "0.5", "1.0"}
        for p in ("0.0", "0.5", "1.0"):
            assert set(metrics[system][p].keys()) == expected_keys
            for key, cell in metrics[system][p].items():
                assert set(cell.keys()) == {
                    "undefined", "median", "ci_lo", "ci_hi",
                    "n_basins_with_data", "n_basins_total",
                    "n_undefined_units", "n_total_units"}


def test_committed_artifact_a20_persistence_p1_invariant(committed_artifact):
    """The exact F-1-closing invariant: persistence/p=1.0's KGE and
    peak-timing must be reported undefined with count 30/30 -- never a
    fabricated number -- and every other (system, p) cell has 0 undefined
    for these two metrics (matches the R1-002 A20 census exactly)."""
    metrics = committed_artifact["metrics"]
    for key in ("kge", "peak_timing_mean_abs_lag_days"):
        c = metrics["persistence"]["1.0"][key]
        assert c["undefined"] is True
        assert c["n_basins_with_data"] == 0
        assert c["n_undefined_units"] == 30
        assert c["n_total_units"] == 30
    for system in ar.ALL_SYSTEMS:
        for p in ("0.0", "0.5", "1.0"):
            if system == "persistence" and p == "1.0":
                continue
            for key in ("kge", "peak_timing_mean_abs_lag_days"):
                assert metrics[system][p][key]["n_undefined_units"] == 0


def test_committed_artifact_hybrid_b_flux_schema(committed_artifact):
    flux = committed_artifact["hybrid_b_assim_flux_mm"]
    assert set(flux.keys()) == {"0.0", "0.5", "1.0"}
    for p in ("0.0", "0.5", "1.0"):
        entry = flux[p]
        assert set(entry.keys()) == {"per_basin_mm", "median_mm", "min_mm", "max_mm"}
        assert len(entry["per_basin_mm"]) == 30
        assert entry["min_mm"] <= entry["median_mm"] <= entry["max_mm"]
    # p=1.0: no computational path from AR to output, so flux is exactly 0
    # everywhere (matches the manuscript's own "0.0000 at p=1.0" claim).
    assert flux["1.0"]["max_mm"] == pytest.approx(0.0)
    assert flux["1.0"]["median_mm"] == pytest.approx(0.0)


def test_committed_md_table_headers_have_no_stray_pipes():
    """Regression guard for the F-3-class defect: a literal '|' inside a
    markdown table cell/header silently adds columns. Every header row here
    must have exactly 10 columns (System + 9 metrics)."""
    p = RESULTS / "descriptive_metrics.md"
    if not p.exists():
        pytest.skip("results/descriptive_metrics.md not yet generated")
    text = p.read_text()
    header_lines = [l for l in text.splitlines() if l.startswith("| System |")]
    assert len(header_lines) == 3  # one per p-level
    for line in header_lines:
        assert line.count("|") == 11, line  # 10 columns -> 11 pipes
