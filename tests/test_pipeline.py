# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Pipeline tests (T-004). No model or training code is exercised here.

The load-bearing test is `test_ar_channel_is_lagged`: it is the only thing standing
between the study and silently training on `q_t`. `test_leakage_probe_actually_fails`
proves that probe has teeth by injecting an off-by-one and asserting the probe rejects
it — a test that cannot fail is not evidence.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from data import cache, masking, normalize, pipeline
from data.config import (
    BLOCK_MEAN_LEN, CFS_TO_MM_DAY, DYNAMIC_FEATURES, MASK_LEVELS, SEQ_LEN,
    SPLIT_ORDER, STATIC_FEATURES, WARMUP_LEN,
)
from data.loading import assert_no_forbidden, read_forcing, read_streamflow
from data.splits import split_bounds

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def bundle():
    return pipeline.load()


def _synthetic_bundle(n_basins=2, n_days=1000, seq_len=20, warmup=5):
    """A bundle whose discharge is a strictly increasing ramp per basin.

    Strict monotonicity is what makes the AR-lag assertion sharp: q values are
    globally unique, so `q_ar[i] == y[i-1]` can only hold for the correct lag.
    """
    dates = pd.date_range("1980-01-01", periods=n_days, freq="D").to_numpy().astype(
        "datetime64[D]")
    q = np.stack([np.arange(n_days, dtype=np.float32) + 1000.0 * b
                  for b in range(n_basins)])
    dynamic = np.zeros((n_basins, n_days, len(DYNAMIC_FEATURES)), dtype=np.float32)
    dynamic[..., 0] = q  # make one forcing column track q so misalignment is visible
    lo, hi = 300, n_days - 1
    starts = np.arange(max(lo, 1), hi - seq_len + 2, dtype=np.int32)
    table = np.stack([np.repeat(np.arange(n_basins, dtype=np.int32), starts.size),
                      np.tile(starts, n_basins)], axis=1).astype(np.int32)
    return {
        "dates": dates, "dynamic": dynamic, "q": q,
        "q_gap": ~np.isfinite(q),
        "static": np.zeros((n_basins, len(STATIC_FEATURES)), dtype=np.float32),
        "windows": {"train": table, "val": table[:0], "test": table[:0]},
        "norm": {
            "dynamic_mean": np.zeros(len(DYNAMIC_FEATURES)),
            "dynamic_std": np.ones(len(DYNAMIC_FEATURES)),
            "static_mean": np.zeros(len(STATIC_FEATURES)),
            "static_std": np.ones(len(STATIC_FEATURES)),
            "q_mean": np.array([0.0]), "q_std": np.array([1.0]),
        },
        "gauge_ids": [f"synth{b}" for b in range(n_basins)],
        "hucs": ["01"] * n_basins,
        "dynamic_features": DYNAMIC_FEATURES, "static_features": STATIC_FEATURES,
        "split_bounds": {"train": (lo, hi), "val": (lo, hi), "test": (lo, hi)},
        "seq_len": seq_len, "warmup_len": warmup,
    }


def _ar_lag_probe(bun):
    """The leakage assertion, factored out so it can be run under a broken AR_LAG."""
    out = pipeline.extract_windows(bun, "train", rows=np.arange(50), normalize=False)
    q_ar, y = out["q_ar"], out["y"]
    # AR at position i must equal the target at position i-1 ...
    assert np.array_equal(q_ar[:, 1:], y[:, :-1]), "AR channel is not the lagged target"
    # ... and must never equal the target at position i.
    assert not np.any(q_ar == y), "AR channel leaks the concurrent target q_t"
    return True


# --------------------------------------------------------------------------- #
# 1. Leakage probe
# --------------------------------------------------------------------------- #


def test_ar_channel_is_lagged():
    """AR channel is q_{t-1}, never q_t, on a strictly increasing synthetic ramp."""
    assert _ar_lag_probe(_synthetic_bundle())


def test_leakage_probe_actually_fails(monkeypatch):
    """Inject an off-by-one (AR_LAG = 0) and prove the probe rejects it."""
    monkeypatch.setattr(pipeline, "AR_LAG", 0)
    with pytest.raises(AssertionError):
        _ar_lag_probe(_synthetic_bundle())


def test_ar_lag_on_real_data(bundle):
    """Same property on the real cache, comparing against raw cached discharge.

    NOTE: this test is self-referential — it compares `q_ar` against `bundle["q"]`,
    the very array a loading bug would have corrupted. It therefore CANNOT detect a
    misalignment between `q` and `dates`. The raw-file tests below are what close
    that hole; do not delete them believing this one covers the same ground.
    """
    out = pipeline.extract_windows(bundle, "test", rows=np.arange(0, 2000, 137),
                                   normalize=False)
    for k in range(len(out["y"])):
        b, s = int(out["basin_idx"][k]), int(out["start_idx"][k])
        expected = bundle["q"][b, s - 1:s - 1 + bundle["seq_len"]]
        assert np.allclose(out["q_ar"][k], np.nan_to_num(expected), equal_nan=False)


def _raw_q_by_date(gauge_id: str, huc: str) -> pd.Series:
    """Observed discharge in mm/day, parsed straight from the CAMELS text files."""
    _, _, area_m2, _ = read_forcing(gauge_id, huc)
    return read_streamflow(gauge_id, huc, area_m2)["q_mm_day"]


def _raw_alignment_probe(bun, basin_rows=(0, 7, 13, 21, 29), n_dates=300):
    """Cached `q[b, i]` must equal the raw observation on `dates[i]`.

    This is the guard against a q/dates misalignment inside `load_basin`. Keyed on
    DATE, never on array index, so a rolled array cannot satisfy it.
    """
    dates = bun["dates"]
    for b in basin_rows:
        raw = _raw_q_by_date(bun["gauge_ids"][b], bun["hucs"][b])
        idx = np.linspace(0, len(dates) - 1, n_dates).astype(int)
        for i in idx:
            want = raw.get(pd.Timestamp(str(dates[i])), np.nan)
            got = float(bun["q"][b, i])
            if not np.isfinite(want):
                assert not np.isfinite(got), (
                    f"{bun['gauge_ids'][b]} {dates[i]}: cached {got}, raw missing")
            else:
                assert abs(got - want) <= 1e-5 * max(1.0, abs(want)), (
                    f"{bun['gauge_ids'][b]} {dates[i]}: cached {got} vs raw {want}")
    return True


def _raw_ar_probe(bun, split="test", n_windows=4, stride=9377):
    """AR channel must equal the raw observation on the calendar day before the target."""
    dates = bun["dates"]
    rows = np.arange(0, min(len(bun["windows"][split]), n_windows * stride), stride)
    out = pipeline.extract_windows(bun, split, rows=rows, normalize=False)
    for k in range(len(rows)):
        b, s = int(out["basin_idx"][k]), int(out["start_idx"][k])
        raw = _raw_q_by_date(bun["gauge_ids"][b], bun["hucs"][b])
        for i in (0, 1, 137, bun["seq_len"] - 1):
            want = raw.get(pd.Timestamp(str(dates[s + i - 1])), np.nan)
            got = float(out["q_ar"][k, i])
            if np.isfinite(want) and not out["mask_flag"][k, i]:
                assert abs(got - want) <= 1e-5 * max(1.0, abs(want)), (
                    f"{bun['gauge_ids'][b]} target {dates[s+i]}: AR {got} but the "
                    f"previous day {dates[s+i-1]} was {want}")
    return True


def test_cached_q_matches_raw_files_by_date(bundle):
    """Catches a q/dates misalignment that the self-referential tests cannot."""
    assert _raw_alignment_probe(bundle)


def test_ar_channel_matches_raw_files(bundle):
    """AR value on each target day equals the raw observation of the previous day."""
    assert _raw_ar_probe(bundle)


@pytest.mark.parametrize("roll", [1, -1])
def test_raw_probes_catch_a_rolled_discharge_array(bundle, roll):
    """Prove the raw-file probes have teeth.

    Rolling `q` by one day relative to `dates` is a realistic loading bug, and at
    roll=-1 the AR channel would carry a FUTURE observation. Both the synthetic probe
    and `test_ar_lag_on_real_data` pass under this corruption; the raw-file probes
    must not.
    """
    bad = dict(bundle)
    bad["q"] = np.roll(bundle["q"], roll, axis=1)
    bad["q_gap"] = ~np.isfinite(bad["q"])

    assert _ar_lag_probe(_synthetic_bundle()), "sanity: synthetic probe still passes"
    with pytest.raises(AssertionError):
        _raw_alignment_probe(bad)
    with pytest.raises(AssertionError):
        _raw_ar_probe(bad)


# --------------------------------------------------------------------------- #
# 2. Normalization depends on train dates only
# --------------------------------------------------------------------------- #


def test_normalization_uses_train_split_only(bundle):
    lo, hi = bundle["split_bounds"]["train"]
    full = normalize.fit(bundle["dynamic"], bundle["q"], bundle["static"], lo, hi)

    # Physically delete val+test, then refit with rebased bounds.
    truncated = normalize.fit(bundle["dynamic"][:, lo:hi + 1],
                              bundle["q"][:, lo:hi + 1],
                              bundle["static"], 0, hi - lo)

    assert np.array_equal(full.dynamic_mean, truncated.dynamic_mean)
    assert np.array_equal(full.dynamic_std, truncated.dynamic_std)
    assert full.q_mean == truncated.q_mean
    assert full.q_std == truncated.q_std

    # And the cached statistics are the ones fitted on train.
    cached = normalize.Normalizer.from_dict(bundle["norm"])
    assert np.allclose(cached.dynamic_mean, full.dynamic_mean)
    assert cached.q_mean == pytest.approx(full.q_mean)


def test_near_zero_variance_feature_is_a_hard_error(bundle):
    """A constant feature must raise, not be silently floored with an epsilon.

    This is the guard that `swe` should have tripped. An epsilon floor hides a dead
    channel and turns any later nonzero value into a ~1e8 normalized magnitude.
    """
    lo, hi = bundle["split_bounds"]["train"]
    dyn = bundle["dynamic"].copy()
    dyn[:, :, 0] = 3.5  # constant precipitation

    with pytest.raises(ValueError, match=r"train-split SD < "):
        normalize.fit(dyn, bundle["q"], bundle["static"], lo, hi,
                      dynamic_names=bundle["dynamic_features"],
                      static_names=bundle["static_features"])

    # The offending feature is named, so the error is actionable.
    try:
        normalize.fit(dyn, bundle["q"], bundle["static"], lo, hi,
                      dynamic_names=bundle["dynamic_features"],
                      static_names=bundle["static_features"])
    except ValueError as exc:
        assert bundle["dynamic_features"][0] in str(exc)

    # A constant static column is caught too.
    st = bundle["static"].copy()
    st[:, 2] = 0.75
    with pytest.raises(ValueError, match=r"static feature"):
        normalize.fit(bundle["dynamic"], bundle["q"], st, lo, hi,
                      dynamic_names=bundle["dynamic_features"],
                      static_names=bundle["static_features"])


def test_swe_is_gone_and_features_number_eight(bundle):
    assert "swe" not in bundle["dynamic_features"]
    assert len(bundle["dynamic_features"]) == 8
    assert bundle["dynamic"].shape[-1] == 8


def test_all_cached_features_carry_variance(bundle):
    from data.config import MIN_FEATURE_SD
    lo, hi = bundle["split_bounds"]["train"]
    sd = bundle["dynamic"][:, lo:hi + 1, :].reshape(-1, 8).std(axis=0)
    assert (sd > MIN_FEATURE_SD).all(), dict(zip(bundle["dynamic_features"], sd))


def test_normalization_excludes_missing_q(bundle):
    """NaN discharge must not be folded in as zero."""
    lo, hi = bundle["split_bounds"]["train"]
    q = bundle["q"].copy()
    q[0, lo:lo + 400] = np.nan
    n = normalize.fit(bundle["dynamic"], q, bundle["static"], lo, hi)
    zero_filled = normalize.fit(bundle["dynamic"], np.nan_to_num(q, nan=0.0),
                                bundle["static"], lo, hi)
    assert n.q_mean != zero_filled.q_mean
    assert n.q_mean > zero_filled.q_mean  # dropping values beats diluting with zeros


# --------------------------------------------------------------------------- #
# 3. Windows never cross a split boundary
# --------------------------------------------------------------------------- #


def test_no_window_crosses_a_split_boundary(bundle):
    bounds = bundle["split_bounds"]
    L = bundle["seq_len"]
    for split in SPLIT_ORDER:
        lo, hi = bounds[split]
        tbl = bundle["windows"][split]
        assert len(tbl) > 0
        starts = tbl[:, 1].astype(np.int64)
        assert starts.min() >= max(lo, 1)
        assert (starts + L - 1).max() <= hi
        assert starts.min() >= 1, "AR predecessor day must exist"


def test_window_counts_match_split_lengths(bundle):
    n_basins = len(bundle["gauge_ids"])
    for split, (lo, hi) in bundle["split_bounds"].items():
        expected = (hi - lo + 1) - bundle["seq_len"] + 1
        assert len(bundle["windows"][split]) == expected * n_basins


def test_targets_lie_inside_split_dates(bundle):
    dates = bundle["dates"]
    from data.config import SPLITS
    for split in SPLIT_ORDER:
        s64, e64 = np.datetime64(SPLITS[split][0]), np.datetime64(SPLITS[split][1])
        tbl = bundle["windows"][split]
        sel = tbl[:: max(1, len(tbl) // 500)]
        for _, start in sel:
            assert dates[int(start)] >= s64
            assert dates[int(start) + bundle["seq_len"] - 1] <= e64


def test_warmup_excluded_from_valid_targets(bundle):
    out = pipeline.extract_windows(bundle, "train", rows=np.arange(16))
    assert not out["y_valid"][:, :WARMUP_LEN].any()
    assert out["y_valid"][:, WARMUP_LEN:].any()


# --------------------------------------------------------------------------- #
# 4. Masking generators
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("p", MASK_LEVELS)
def test_iid_mask_rate(p):
    m = masking.iid_mask(400, SEQ_LEN, p, seed=1000)
    assert m.mean() == pytest.approx(p, abs=0.02)


@pytest.mark.parametrize("p", MASK_LEVELS)
def test_block_mask_rate_is_exact_per_window(p):
    m = masking.block_mask(200, SEQ_LEN, p, seed=1000)
    target = int(round(p * SEQ_LEN))
    assert set(m.sum(axis=1).tolist()) == {target}
    assert m.mean() == pytest.approx(target / SEQ_LEN, abs=1e-12)


def test_block_mask_mean_run_length():
    """Mean run length ~30 days, excluding p in {0, 1} where runs are degenerate."""
    for p in MASK_LEVELS:
        if p in (0.0, 1.0):
            continue
        m = masking.block_mask(300, SEQ_LEN, p, seed=1000)
        runs = np.concatenate([masking.run_lengths(r) for r in m])
        assert runs.sum() == m.sum()
        assert runs.mean() == pytest.approx(BLOCK_MEAN_LEN, rel=0.35), (
            f"p={p} mean run {runs.mean():.1f}")


@pytest.mark.parametrize("pattern", ["iid", "block"])
def test_mask_seed_determinism(pattern):
    a = masking.make_mask(pattern, 64, 0.4, seed=1000)
    b = masking.make_mask(pattern, 64, 0.4, seed=1000)
    c = masking.make_mask(pattern, 64, 0.4, seed=1001)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("pattern", ["iid", "block"])
def test_p0_and_p1_are_deterministic(pattern):
    for p, want in ((0.0, False), (1.0, True)):
        for seed in (1000, 1001, 7):
            m = masking.make_mask(pattern, 32, p, seed=seed)
            assert m.all() if want else not m.any()
    # p=0 and p=1 are identical across patterns (design.md §k grid notes)
    assert np.array_equal(masking.make_mask("iid", 8, 0.0, 1000),
                          masking.make_mask("block", 8, 0.0, 1000))
    assert np.array_equal(masking.make_mask("iid", 8, 1.0, 1000),
                          masking.make_mask("block", 8, 1.0, 1000))


def test_block_mask_per_position_edge_deficit_is_documented():
    """Per-position coverage is NOT uniform; pin the known edge deficit.

    Asserted rather than merely noted so that a future "fix" to placement has to
    confront this test and the docstring in masking.block_mask together.
    """
    m = masking.block_mask(4000, SEQ_LEN, 0.5, seed=1000)
    per_pos = m.mean(axis=0)
    assert per_pos[0] < 0.10           # first positions markedly under-masked
    assert per_pos[-1] < 0.10
    assert per_pos[SEQ_LEN // 2] == pytest.approx(0.5, abs=0.10)
    # The consequences that make it tolerable:
    assert m.sum(axis=1).std() == 0.0                       # exact per-window count
    assert m[:, WARMUP_LEN:].mean() == pytest.approx(0.5, abs=0.02)


def test_extract_windows_handles_an_empty_row_selection(bundle):
    """An empty shard must return empty arrays, not raise from a numpy reduction."""
    out = pipeline.extract_windows(bundle, "val", rows=np.array([], dtype=np.int64))
    assert out["x"].shape == (0, bundle["seq_len"], len(DYNAMIC_FEATURES))
    for k in ("q_ar", "y", "y_valid", "mask_flag", "gap_ar", "mask_deliberate"):
        assert out[k].shape[0] == 0
    assert out["basin_idx"].shape == (0,)


def test_mask_rejects_out_of_range_p():
    with pytest.raises(ValueError):
        masking.iid_mask(4, SEQ_LEN, 1.5, seed=0)
    with pytest.raises(ValueError):
        masking.block_mask(4, SEQ_LEN, -0.1, seed=0)


# --------------------------------------------------------------------------- #
# 5. Deliberate masks vs real gaps
# --------------------------------------------------------------------------- #


def test_deliberate_and_real_gaps_never_conflate(bundle):
    """Inject a synthetic gap and check the two channels stay distinguishable."""
    bun = dict(bundle)
    bun["q"] = bundle["q"].copy()
    bun["q_gap"] = bundle["q_gap"].copy()

    lo, _ = bundle["split_bounds"]["test"]
    gap_slice = slice(lo + 10, lo + 25)
    bun["q"][0, gap_slice] = np.nan
    bun["q_gap"][0, gap_slice] = True

    rows = np.where(bundle["windows"]["test"][:, 0] == 0)[0][:5]
    n = len(rows)
    deliberate = masking.iid_mask(n, bundle["seq_len"], 0.3, seed=1000)
    out = pipeline.extract_windows(bun, "test", rows=rows, deliberate_mask=deliberate)

    # The real gap is recorded in gap_ar and NOT in mask_deliberate.
    assert out["gap_ar"].any(), "injected gap did not reach gap_ar"
    assert np.array_equal(out["mask_deliberate"], deliberate)
    assert np.array_equal(out["mask_flag"], deliberate | out["gap_ar"])
    # There is at least one position that is a real gap but not deliberately masked.
    assert (out["gap_ar"] & ~out["mask_deliberate"]).any()
    # Counts are separately recoverable.
    assert out["gap_ar"].sum() != out["mask_deliberate"].sum()


def test_real_gaps_are_absent_in_the_selected_basins(bundle):
    """All 30 selected basins have zero missing discharge in all three splits."""
    for split, (lo, hi) in bundle["split_bounds"].items():
        assert not bundle["q_gap"][:, lo:hi + 1].any(), f"unexpected gap in {split}"


def test_the_one_real_gap_reaching_the_ar_channel(bundle):
    """`02137727` has no discharge before 1980-10-01, so the AR predecessor of its
    first train window is genuinely unobserved.

    Splits are gap-free, but the AR channel reads one day *before* the window start,
    so exactly one real gap can surface there. It must be flagged and filled, never
    passed through as a value.
    """
    bi = bundle["gauge_ids"].index("02137727")
    lo, _ = bundle["split_bounds"]["train"]
    assert bundle["q_gap"][bi, lo - 1], "expected the precursor day to be unobserved"

    rows = np.where(bundle["windows"]["train"][:, 0] == bi)[0][:1]
    out = pipeline.extract_windows(bundle, "train", rows=rows, normalize=False)
    assert out["gap_ar"][0, 0]
    assert out["mask_flag"][0, 0]
    assert not out["mask_deliberate"][0, 0]
    q_mean = normalize.Normalizer.from_dict(bundle["norm"]).q_mean
    assert float(out["q_ar"][0, 0]) == pytest.approx(q_mean)
    assert np.isfinite(out["q_ar"]).all()


def test_masked_ar_uses_fill_not_zero_flow(bundle):
    """Masked AR entries carry the train mean in raw units, not literal zero flow."""
    rows = np.arange(8)
    n = len(rows)
    deliberate = np.ones((n, bundle["seq_len"]), dtype=bool)
    out = pipeline.extract_windows(bundle, "train", rows=rows,
                                   deliberate_mask=deliberate, normalize=False)
    q_mean = normalize.Normalizer.from_dict(bundle["norm"]).q_mean
    assert np.allclose(out["q_ar"], q_mean)
    assert q_mean > 0.0
    # In normalized space the same fill is exactly 0.0.
    out_n = pipeline.extract_windows(bundle, "train", rows=rows,
                                     deliberate_mask=deliberate, normalize=True)
    assert np.all(out_n["q_ar"] == 0.0)


# --------------------------------------------------------------------------- #
# 6. Cache
# --------------------------------------------------------------------------- #


def test_cache_roundtrip_is_exact(bundle, tmp_path):
    cache.write(bundle, tmp_path)
    back = cache.read(tmp_path)
    # equal_nan for the float arrays: `q` legitimately holds NaN on days outside the
    # three splits, and NaN != NaN would make a correct round-trip look broken.
    for key in ("dynamic", "q", "static"):
        assert np.array_equal(bundle[key], back[key], equal_nan=True), key
    for key in ("dates", "q_gap"):
        assert np.array_equal(bundle[key], back[key]), key
    for split in SPLIT_ORDER:
        assert np.array_equal(bundle["windows"][split], back["windows"][split])
    for k, v in bundle["norm"].items():
        assert np.array_equal(np.asarray(v), back["norm"][k]), k
    assert back["gauge_ids"] == list(bundle["gauge_ids"])
    assert back["seq_len"] == bundle["seq_len"]


def test_cache_build_is_deterministic(bundle, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    cache.write(bundle, a)
    cache.write(bundle, b)
    assert cache.checksums(a) == cache.checksums(b)


# --------------------------------------------------------------------------- #
# 7. Unit conversion re-verified from the cache
# --------------------------------------------------------------------------- #


def test_cfs_to_mm_day_from_cache(bundle):
    gauge, huc = "01013500", "01"
    bi = bundle["gauge_ids"].index(gauge)
    _, _, area_m2, _ = read_forcing(gauge, huc)
    assert int(area_m2) == 2260093113

    raw = read_streamflow(gauge, huc, area_m2)
    date = np.datetime64("1980-01-01")
    di = int(np.where(bundle["dates"] == date)[0][0])

    q_cfs = float(raw.loc[pd.Timestamp(str(date)), "q_cfs"])
    assert q_cfs == pytest.approx(655.0)
    hand = q_cfs * CFS_TO_MM_DAY / area_m2
    assert hand == pytest.approx(0.7090446730344352, rel=1e-12)
    assert float(bundle["q"][bi, di]) == pytest.approx(hand, rel=1e-6)


# --------------------------------------------------------------------------- #
# 8. PET
# --------------------------------------------------------------------------- #


def test_pet_non_negative_and_finite(bundle):
    pi = DYNAMIC_FEATURES.index("pet")
    pet = bundle["dynamic"][:, :, pi]
    assert np.isfinite(pet).all()
    assert (pet >= 0.0).all()


def test_pet_peaks_in_summer(bundle):
    pi = DYNAMIC_FEATURES.index("pet")
    months = bundle["dates"].astype("datetime64[M]").astype(int) % 12 + 1
    pet = bundle["dynamic"][:, :, pi]
    # Northern-hemisphere basins only (all 30 are CONUS).
    summer = pet[:, np.isin(months, [6, 7, 8])].mean(axis=1)
    winter = pet[:, np.isin(months, [12, 1, 2])].mean(axis=1)
    assert (summer > winter).all()
    monthly = np.array([pet[:, months == m].mean() for m in range(1, 13)])
    assert int(monthly.argmax()) + 1 in (6, 7, 8)


def test_pet_matches_the_audited_implementation():
    """The extracted copy must agree bit-for-bit with src/data_audit.py."""
    import importlib.util
    from data.pet import priestley_taylor_pet as pipeline_pet

    spec = importlib.util.spec_from_file_location(
        "audit_mod", pipeline.__file__.rsplit("/src/", 1)[0] + "/src/data_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    rng = np.random.default_rng(0)
    d = pd.date_range("1985-01-01", periods=800, freq="D")
    args = (d, rng.uniform(50, 400, 800), rng.uniform(3e4, 5e4, 800),
            rng.uniform(-5, 35, 800), rng.uniform(-20, 20, 800),
            rng.uniform(100, 2500, 800), 42.0, 700.0)
    a = pipeline_pet(*args)
    b = audit.priestley_taylor_pet(*args)
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------- #
# 9. Forbidden features
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", ["frac_q_zero", "runoff_ratio", "mean_q_mm_day"])
def test_forbidden_feature_assertion_fires(bad):
    with pytest.raises(ValueError, match="forbidden feature"):
        assert_no_forbidden(STATIC_FEATURES + [bad])


def test_permitted_static_vector_passes():
    assert_no_forbidden(STATIC_FEATURES)
    assert len(STATIC_FEATURES) == 10


def test_load_statics_rejects_forbidden(bundle):
    from data.loading import load_statics, selected_basins
    with pytest.raises(ValueError, match="forbidden feature"):
        load_statics(selected_basins(), STATIC_FEATURES + ["runoff_ratio"])


def test_cached_static_features_are_permitted(bundle):
    assert bundle["static_features"] == STATIC_FEATURES
    assert_no_forbidden(bundle["static_features"])


# --------------------------------------------------------------------------- #
# 10. Provenance
# --------------------------------------------------------------------------- #


def test_bundle_covers_the_thirty_selected_basins(bundle):
    from data.config import BASINS_JSON
    want = sorted(json.loads(BASINS_JSON.read_text())["gauge_ids"])
    assert sorted(bundle["gauge_ids"]) == want
    assert len(want) == 30


def test_split_day_counts(bundle):
    assert pipeline.split_day_counts(bundle) == {
        "train": 5478, "val": 1827, "test": 3652}
