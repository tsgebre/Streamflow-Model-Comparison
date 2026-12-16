# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Model tests (T-005). `hybrid_b` is T-006 and is not covered here.

The load-bearing test is `test_lstm_f_is_invariant_to_the_ar_channel`, with
`test_lstm_f_invariance_test_actually_fails` proving it has teeth by mis-wiring the
input assembly. `lstm_f` is the reference point at p = 1.0, so if it could see the AR
channel the whole robustness axis would be meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import losses
from data import pipeline
from data.masking import make_mask
from models import climatology, lstm, persistence
from models.augment import sample_augmentation

torch.use_deterministic_algorithms(True)


@pytest.fixture(scope="module")
def bundle():
    return pipeline.load()


@pytest.fixture(scope="module")
def batch(bundle):
    rows = np.arange(0, 24)
    out = pipeline.extract_windows(bundle, "train", rows=rows)
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
            for k, v in out.items()}


@pytest.fixture(scope="module")
def basin_var(bundle):
    return torch.from_numpy(losses.basin_train_variance(bundle))


def _t(batch, key):
    return batch[key].float() if batch[key].dtype != torch.bool else batch[key]


def _run(model, batch):
    return model(_t(batch, "x"), _t(batch, "s"),
                 _t(batch, "q_ar"), batch["mask_flag"])


# --------------------------------------------------------------------------- #
# 1. lstm_f must not see the AR channel
# --------------------------------------------------------------------------- #


def _lstm_f_invariance_probe(model, batch):
    """`lstm_f` output must be bit-identical under arbitrary AR and mask values.

    Coverage matters here, and three leak classes were found by TESTER to slip past an
    earlier version of this probe:

      * a leak through `mask_flag` rather than `q_ar` — the worst class, because
        `lstm_f` is meant to be a FLAT reference line across the robustness axis, and a
        model that sees the mask flag produces a p-dependent curve without ever touching
        the AR values. Hence `mask_flag` is now varied too;
      * a leak active only in `.train()` mode, so the probe runs in both modes;
      * a leak whose weights are zero at initialization and only wake up after a few
        optimizer steps — see `test_lstm_f_invariance_survives_training`.

    `torch.equal` not `allclose`: a 1e-12 magnitude leak is still a leak.
    """
    n, L = batch["q_ar"].shape
    ar_variants = (
        ("zeros", torch.zeros(n, L)),
        ("huge", torch.full((n, L), 1e9)),
        ("negative", torch.full((n, L), -1e9)),
        ("nan", torch.full((n, L), float("nan"))),
        ("posinf", torch.full((n, L), float("inf"))),
        ("neginf", torch.full((n, L), float("-inf"))),
        ("noise", torch.randn(n, L) * 100.0),
        ("the_target", batch["y"].float()),
    )
    mask_variants = (
        ("as_given", batch["mask_flag"]),
        ("all_false", torch.zeros(n, L, dtype=torch.bool)),
        ("all_true", torch.ones(n, L, dtype=torch.bool)),
        ("random", torch.rand(n, L) < 0.5),
    )

    for mode in (False, True):  # eval() then train()
        model.train(mode)
        base = model(_t(batch, "x"), _t(batch, "s")).detach()
        tag = "train" if mode else "eval"
        for ar_label, ar in ar_variants:
            for m_label, m in mask_variants:
                got = model(_t(batch, "x"), _t(batch, "s"), ar, m).detach()
                assert torch.equal(base, got), (
                    f"lstm_f output changed in {tag} mode with "
                    f"AR={ar_label}, mask={m_label}")
    model.eval()
    return True


def test_lstm_f_is_invariant_to_the_ar_channel(batch):
    model = lstm.build("lstm_f", seed=0).eval()
    # This assertion is more load-bearing than the invariance loop: a leak whose weights
    # are zero at init passes the loop but cannot change the channel count.
    assert model.config.input_size == 18
    assert _lstm_f_invariance_probe(model, batch)


def test_lstm_f_has_no_gradient_path_from_the_ar_channel(batch):
    """The structural guarantee: autograd sees no edge from q_ar to the output."""
    model = lstm.build("lstm_f", seed=0).eval()
    ar = torch.zeros_like(_t(batch, "q_ar")).requires_grad_(True)
    out = model(_t(batch, "x"), _t(batch, "s"), ar, batch["mask_flag"])
    (grad,) = torch.autograd.grad(out.sum(), ar, allow_unused=True,
                                  retain_graph=False, materialize_grads=False)
    assert grad is None, "q_ar has a gradient path into lstm_f's output"


def test_lstm_f_invariance_survives_training(bundle, basin_var):
    """A dormant-at-init leak wakes up under optimization; check after real steps."""
    rows = np.arange(8)
    raw = pipeline.extract_windows(bundle, "train", rows=rows)
    b = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
         for k, v in raw.items()}
    model = lstm.build("lstm_f", seed=0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    bv = basin_var[b["basin_idx"].long()].float()
    for _ in range(30):
        opt.zero_grad()
        out = losses.total_loss(model(b["x"].float(), b["s"].float()), b, bv,
                                q_std=2.742, penalties=False)
        out["loss"].backward()
        opt.step()
    assert _lstm_f_invariance_probe(model.eval(), b)


def test_lstm_f_invariance_test_actually_fails(batch):
    """Mis-wire the AR channel into lstm_f and prove the probe rejects it."""

    class MiswiredLSTM(lstm.StreamflowLSTM):
        def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
            b, L, _ = x.shape
            base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
            if q_ar is None:
                return base
            # The bug: leak the AR value into an existing forcing channel, so the
            # channel count still looks correct.
            leaked = base.clone()
            leaked[..., 0] = leaked[..., 0] + q_ar
            return leaked

    model = MiswiredLSTM(lstm.CONFIGS["lstm_f"]).eval()
    with pytest.raises(AssertionError, match="lstm_f output changed"):
        _lstm_f_invariance_probe(model, batch)


def test_probe_catches_a_mask_flag_leak(batch):
    """The leak class an earlier probe missed entirely (found by TESTER).

    A model that sees `mask_flag` but never `q_ar` would give `lstm_f` a p-dependent
    degradation curve, silently destroying its role as a flat reference line.
    """

    class MaskLeak(lstm.StreamflowLSTM):
        def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
            b, L, _ = x.shape
            base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
            if mask_flag is None:
                return base
            leaked = base.clone()
            leaked[..., 0] = leaked[..., 0] + mask_flag.to(x.dtype)
            return leaked

    model = MaskLeak(lstm.CONFIGS["lstm_f"]).eval()
    with pytest.raises(AssertionError, match="lstm_f output changed"):
        _lstm_f_invariance_probe(model, batch)


def test_probe_catches_a_train_mode_only_leak(batch):
    """A leak gated on `self.training` passes an eval()-only probe."""

    class TrainModeLeak(lstm.StreamflowLSTM):
        def assemble_inputs(self, x, s, q_ar=None, mask_flag=None):
            b, L, _ = x.shape
            base = torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)
            if q_ar is None or not self.training:
                return base
            leaked = base.clone()
            leaked[..., 0] = leaked[..., 0] + q_ar
            return leaked

    model = TrainModeLeak(lstm.CONFIGS["lstm_f"])
    with pytest.raises(AssertionError, match="lstm_f output changed in train mode"):
        _lstm_f_invariance_probe(model, batch)


def test_ar_models_do_respond_to_the_ar_channel(batch):
    """Sanity counterpart: the AR configurations must NOT be invariant."""
    for name in ("lstm_a", "lstm_a2", "lstm_c"):
        model = lstm.build(name, seed=0).eval()
        assert model.config.input_size == 20
        a = _run(model, batch).detach()
        b = model(_t(batch, "x"), _t(batch, "s"),
                  torch.zeros_like(_t(batch, "q_ar")), batch["mask_flag"]).detach()
        assert not torch.equal(a, b), f"{name} ignores the AR channel"


def test_lstm_f_refuses_nothing_and_ar_models_require_ar(batch):
    f = lstm.build("lstm_f", seed=0)
    f(_t(batch, "x"), _t(batch, "s"))  # no AR needed
    a = lstm.build("lstm_a", seed=0)
    with pytest.raises(ValueError, match="requires q_ar"):
        a(_t(batch, "x"), _t(batch, "s"))


# --------------------------------------------------------------------------- #
# 2. lstm_c vs lstm_a2 differ only in the penalties
# --------------------------------------------------------------------------- #


def test_lstm_c_matches_lstm_a2_except_for_penalties(batch):
    rep = lstm.config_diff_report("lstm_a2", "lstm_c")
    assert rep["identical_except_penalties"], rep
    assert rep["penalties"] == {"lstm_a2": False, "lstm_c": True}

    a2, c = lstm.build("lstm_a2", seed=0), lstm.build("lstm_c", seed=0)
    assert a2.config.input_size == c.config.input_size == 20
    assert a2.config.augment == c.config.augment is True
    assert lstm.param_count(a2) == lstm.param_count(c)
    # Same seed -> bit-identical weights, so the networks are the same function.
    for (na, pa), (nc, pc) in zip(a2.named_parameters(), c.named_parameters()):
        assert na == nc and torch.equal(pa, pc)
    # And identical outputs on the same batch.
    a2.eval(); c.eval()
    assert torch.equal(_run(a2, batch).detach(), _run(c, batch).detach())


def test_lstm_a_mask_weight_receives_no_gradient(bundle, basin_var):
    """Pin the open issue: lstm_a's mask-flag weight is never trained.

    Documents the measured behaviour so a later change is a deliberate decision rather
    than an accident. See the note at lstm.ZERO_INIT_UNTRAINED_MASK_WEIGHT.
    """
    assert not lstm.CONFIGS["lstm_a"].mask_weight_is_trainable
    assert lstm.CONFIGS["lstm_a2"].mask_weight_is_trainable
    assert lstm.CONFIGS["lstm_c"].mask_weight_is_trainable

    rows = np.arange(16)
    raw = pipeline.extract_windows(bundle, "train", rows=rows)  # no augmentation
    b = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
         for k, v in raw.items()}
    assert not b["mask_deliberate"].any(), "lstm_a trains with no deliberate masking"

    m = lstm.build("lstm_a", seed=0)
    out = losses.total_loss(_run(m, b), b, basin_var[b["basin_idx"].long()].float(),
                            q_std=2.742, penalties=False)
    out["loss"].backward()
    g = m.lstm.weight_ih_l0.grad[:, lstm.MASK_FLAG_CHANNEL]
    assert float(g.abs().max()) == 0.0, "mask-flag weight unexpectedly got gradient"
    # The AR channel itself does get gradient, so the flag is the only dead input.
    assert float(m.lstm.weight_ih_l0.grad[:, lstm.AR_CHANNEL].abs().max()) > 0.0


def test_zero_init_is_the_default_and_zeroes_only_lstm_a_mask_column():
    """Ruling 1 (T-006): zero-init is now the DEFAULT, scoped to lstm_a alone."""
    assert lstm.ZERO_INIT_UNTRAINED_MASK_WEIGHT is True
    a = lstm.build("lstm_a", seed=0)
    assert float(a.lstm.weight_ih_l0[:, lstm.MASK_FLAG_CHANNEL].abs().max()) == 0.0
    assert float(a.lstm.weight_ih_l0[:, lstm.AR_CHANNEL].abs().max()) > 0.0
    # lstm_a2 and lstm_c train the weight, so it must NOT be zeroed for them.
    for name in ("lstm_a2", "lstm_c"):
        m = lstm.build(name, seed=0)
        assert float(m.lstm.weight_ih_l0[:, lstm.MASK_FLAG_CHANNEL].abs().max()) > 0.0


def test_lstm_a_flag_flip_delta_is_exactly_zero_at_init(batch):
    """Ruling 1, the acceptance check: secondary contrast 3's noise source is gone.

    Under random init, flipping only the mask flag shifted lstm_a's predictions by a
    mean 0.0803 mm/day of initialization noise (TESTER, T-005). With the zero-init
    default the same flip must move predictions by EXACTLY 0.0 — bit-identical, since
    the flag's weight column is zero and nothing else in the input changes.
    """
    model = lstm.build("lstm_a", seed=0).eval()
    n, L = batch["q_ar"].shape
    q = _t(batch, "q_ar")
    off = model(_t(batch, "x"), _t(batch, "s"), q,
                torch.zeros(n, L, dtype=torch.bool)).detach()
    on = model(_t(batch, "x"), _t(batch, "s"), q,
               torch.ones(n, L, dtype=torch.bool)).detach()
    assert torch.equal(off, on)
    assert float((on - off).abs().max()) == 0.0


def test_random_init_branch_shows_the_noise_the_ruling_removed(batch, monkeypatch):
    """The pre-ruling behaviour, retained via override so the contrast stays failable:
    with random init the same flag flip DOES move predictions."""
    monkeypatch.setattr(lstm, "ZERO_INIT_UNTRAINED_MASK_WEIGHT", False)
    model = lstm.build("lstm_a", seed=0).eval()
    assert float(model.lstm.weight_ih_l0[:, lstm.MASK_FLAG_CHANNEL].abs().max()) > 0.0
    n, L = batch["q_ar"].shape
    q = _t(batch, "q_ar")
    off = model(_t(batch, "x"), _t(batch, "s"), q,
                torch.zeros(n, L, dtype=torch.bool)).detach()
    on = model(_t(batch, "x"), _t(batch, "s"), q,
               torch.ones(n, L, dtype=torch.bool)).detach()
    assert not torch.equal(off, on), "random init should shift predictions under a flip"


# --------------------------------------------------------------------------- #
# 3. persistence
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("p", [0.0, 0.3, 0.7, 1.0])
def test_persistence_carry_forward(bundle, p):
    means = persistence.train_basin_means(bundle)
    rows = np.arange(12)
    raw = pipeline.extract_windows(bundle, "train", rows=rows, normalize=False)
    mask = make_mask("iid", len(rows), p, seed=1000, seq_len=bundle["seq_len"])
    out = pipeline.extract_windows(bundle, "train", rows=rows,
                                   deliberate_mask=mask, normalize=False)
    pred = persistence.predict(raw["q_ar"], out["mask_flag"], means, out["basin_idx"])

    flag = out["mask_flag"]
    if p == 0.0:
        # Nothing withheld anywhere except the one genuine gap; elsewhere Q_hat = q_{t-1}.
        assert np.allclose(pred[~flag], raw["q_ar"][~flag])
    if p == 1.0:
        # Everything withheld -> the per-basin constant, for every position.
        expected = means[out["basin_idx"]][:, None]
        assert np.allclose(pred, np.broadcast_to(expected, pred.shape))
        assert len(np.unique(pred)) <= len(np.unique(out["basin_idx"]))
    # Observed positions always reproduce the observation exactly.
    assert np.allclose(pred[~flag], raw["q_ar"][~flag])
    # Every masked position equals either a carried value or the fallback.
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


def test_persistence_carries_the_most_recent_unmasked_value():
    """Hand-built case: values 10,20,30,40,50 with positions 1..3 withheld."""
    q = np.array([[10.0, 20.0, 30.0, 40.0, 50.0]], dtype=np.float32)
    m = np.array([[False, True, True, True, False]])
    pred = persistence.predict(q, m, np.array([7.0], dtype=np.float32),
                               np.array([0]))
    assert pred.tolist() == [[10.0, 10.0, 10.0, 10.0, 50.0]]


def test_persistence_falls_back_before_any_observation():
    q = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)
    m = np.array([[True, True, False]])
    pred = persistence.predict(q, m, np.array([7.5], dtype=np.float32), np.array([0]))
    assert pred.tolist() == [[7.5, 7.5, 30.0]]


# --------------------------------------------------------------------------- #
# 4. climatology
# --------------------------------------------------------------------------- #


def test_climatology_uses_train_dates_only(bundle):
    base = climatology.fit(bundle)

    corrupted = dict(bundle)
    corrupted["q"] = bundle["q"].copy()
    for split in ("val", "test"):
        lo, hi = bundle["split_bounds"][split]
        corrupted["q"][:, lo:hi + 1] = 1e6
    after = climatology.fit(corrupted)
    assert np.array_equal(base, after), "climatology leaked val/test discharge"


def test_climatology_shape_and_seasonality(bundle):
    table = climatology.fit(bundle)
    assert table.shape == (30, 365)
    assert np.isfinite(table).all()
    assert (table >= 0).all()
    # A snow-dominated basin should peak in spring/summer, not midwinter.
    bi = bundle["gauge_ids"].index("12048000")
    assert table[bi].argmax() not in range(0, 31)


def test_climatology_smoothing_is_plus_minus_five_days(bundle):
    """Amendment A8: 11-day centred window. Verified by reproducing one cell."""
    lo, hi = bundle["split_bounds"]["train"]
    dates, q = bundle["dates"][lo:hi + 1], bundle["q"][:, lo:hi + 1]
    doy = climatology.day_of_year_index(dates)
    table = climatology.fit(bundle, half_width=5)
    target, b = 100, 3
    wanted = [(target + d) % 365 for d in range(-5, 6)]
    sel = np.isin(doy, wanted) & np.isfinite(q[b])
    assert table[b, target] == pytest.approx(q[b][sel].mean(), rel=1e-5)
    # A different half-width gives a different answer, so the parameter is live.
    assert not np.allclose(table, climatology.fit(bundle, half_width=15))


def test_climatology_predict_matches_the_table(bundle):
    table = climatology.fit(bundle)
    rows = np.arange(6)
    out = pipeline.extract_windows(bundle, "test", rows=rows)
    pred = climatology.predict(table, bundle, out["basin_idx"], out["start_idx"],
                               bundle["seq_len"])
    assert pred.shape == (len(rows), bundle["seq_len"])
    b, s = int(out["basin_idx"][0]), int(out["start_idx"][0])
    doy = climatology.day_of_year_index(bundle["dates"][s:s + 1])[0]
    assert pred[0, 0] == pytest.approx(table[b, doy])


# --------------------------------------------------------------------------- #
# 5. Non-negativity under adversarial inputs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["lstm_f", "lstm_a", "lstm_a2", "lstm_c"])
def test_outputs_non_negative_under_finite_adversarial_inputs(batch, name):
    """Non-negativity under FINITE extremes.

    Deliberately scoped to finite inputs: `softplus(NaN) = NaN`, so "output >= 0" is
    vacuous for non-finite forcings and asserting it would overstate what is
    established. Non-finite forcings cannot occur in practice — `load_basin` raises if
    any Daymet record has a gap — and `test_forcings_are_finite_in_the_cache` pins that.
    """
    model = lstm.build(name, seed=0).eval()
    n, L, F = batch["x"].shape
    S = batch["s"].shape[-1]
    for label, x, s in (
        ("extreme precip", torch.full((n, L, F), 50.0), _t(batch, "s")),
        ("extreme negative", torch.full((n, L, F), -50.0), _t(batch, "s")),
        ("extreme statics", _t(batch, "x"), torch.full((n, S), 30.0)),
        ("mixed extremes", torch.randn(n, L, F) * 100.0, torch.randn(n, S) * 100.0),
    ):
        out = model(x, s, _t(batch, "q_ar"), batch["mask_flag"])
        assert torch.isfinite(out).all(), f"{name}: non-finite output on {label}"
        assert (out >= 0).all(), f"{name}: negative discharge on {label}"


def test_forcings_are_finite_in_the_cache(bundle):
    """The precondition that makes the non-negativity scoping above sound."""
    assert np.isfinite(bundle["dynamic"]).all()
    assert np.isfinite(bundle["static"]).all()


def test_recession_qualifying_day_count_is_reported(batch, basin_var):
    """§(j) requires the denominator alongside the rate."""
    m = lstm.build("lstm_c", seed=0)
    bv = basin_var[batch["basin_idx"].long()].float()
    out = losses.total_loss(_run(m, batch), batch, bv, q_std=2.742, penalties=True,
                            lambda_mb=0.1, lambda_rec=0.1)
    assert "rec_n_days" in out
    n = int(out["rec_n_days"])
    expected = int(losses.recession_qualifying_days(
        batch["prcp_raw"], batch["tmean_raw"], batch["y_valid"]))
    assert n == expected
    # A thin-support batch is flagged by a small count, not by the rate.
    tiny = dict(batch)
    tiny["prcp_raw"] = torch.ones_like(batch["prcp_raw"])
    assert int(losses.recession_qualifying_days(
        tiny["prcp_raw"], batch["tmean_raw"], batch["y_valid"])) == 0


def test_persistence_and_climatology_non_negative(bundle):
    assert (persistence.train_basin_means(bundle) >= 0).all()
    assert (climatology.fit(bundle) >= 0).all()


# --------------------------------------------------------------------------- #
# 6. Gradients
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["lstm_f", "lstm_a", "lstm_a2", "lstm_c"])
def test_every_parameter_gets_a_finite_gradient(batch, basin_var, name):
    model = lstm.build(name, seed=0)
    y_hat = _run(model, batch)
    bv = basin_var[batch["basin_idx"].long()].float()
    out = losses.total_loss(y_hat, batch, bv, q_std=2.742,
                            penalties=model.config.penalties,
                            lambda_mb=0.1, lambda_rec=0.1)
    out["loss"].backward()

    for pname, p in model.named_parameters():
        assert p.grad is not None, f"{name}: {pname} has no gradient"
        assert torch.isfinite(p.grad).all(), f"{name}: {pname} gradient not finite"
        assert p.grad.abs().sum() > 0, f"{name}: {pname} gradient identically zero"
    assert torch.isfinite(out["loss"]).all()


def test_loss_is_finite_when_everything_is_masked(batch, basin_var):
    model = lstm.build("lstm_c", seed=0)
    b = dict(batch)
    b["mask_flag"] = torch.ones_like(batch["mask_flag"])
    y_hat = _run(model, b)
    bv = basin_var[b["basin_idx"].long()].float()
    out = losses.total_loss(y_hat, b, bv, q_std=2.742, penalties=True,
                            lambda_mb=0.1, lambda_rec=0.1)
    assert torch.isfinite(out["loss"])


# --------------------------------------------------------------------------- #
# 7. Determinism
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["lstm_f", "lstm_a2", "lstm_c"])
def test_same_seed_same_loss_bitwise(batch, basin_var, name):
    def one(seed):
        m = lstm.build(name, seed=seed)
        y_hat = _run(m, batch)
        bv = basin_var[batch["basin_idx"].long()].float()
        return losses.total_loss(y_hat, batch, bv, q_std=2.742,
                                 penalties=m.config.penalties,
                                 lambda_mb=0.1, lambda_rec=0.1)["loss"].item()

    assert one(0) == one(0)
    assert one(0) != one(1)


def test_augmentation_is_seed_deterministic():
    a = sample_augmentation(32, 270, np.random.default_rng(0))
    b = sample_augmentation(32, 270, np.random.default_rng(0))
    c = sample_augmentation(32, 270, np.random.default_rng(1))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_augmentation_spans_the_full_range():
    """p ~ U(0,1) continuous, 50/50 iid/block (amendment A6)."""
    m = sample_augmentation(2000, 270, np.random.default_rng(0))
    rates = m.mean(axis=1)
    assert rates.mean() == pytest.approx(0.5, abs=0.05)
    assert rates.min() < 0.05 and rates.max() > 0.95
    # Continuous, not the 11-point grid: many distinct rates.
    assert len(np.unique(np.round(rates, 3))) > 100


# --------------------------------------------------------------------------- #
# 8. Tiny-overfit sanity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["lstm_f", "lstm_a", "lstm_a2", "lstm_c"])
def test_tiny_overfit_drives_the_loss_down(bundle, basin_var, name):
    rows = np.arange(8)
    raw = pipeline.extract_windows(bundle, "train", rows=rows)
    b = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
         for k, v in raw.items()}
    model = lstm.build(name, seed=0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    bv = basin_var[b["basin_idx"].long()].float()

    first = last = None
    for step in range(150):
        opt.zero_grad()
        out = losses.total_loss(_run(model, b), b, bv, q_std=2.742,
                                penalties=model.config.penalties,
                                lambda_mb=0.1, lambda_rec=0.1)
        out["loss"].backward()
        opt.step()
        if step == 0:
            first = out["loss"].item()
        last = out["loss"].item()

    assert last < 0.5 * first, f"{name}: loss {first:.4f} -> {last:.4f}, not learning"


# --------------------------------------------------------------------------- #
# 9. Penalty terms fire only when violated
# --------------------------------------------------------------------------- #


def test_mass_balance_penalty_fires_only_on_excess():
    valid = torch.ones(2, 10, dtype=torch.bool)
    prcp = torch.full((2, 10), 5.0)

    compliant = torch.full((2, 10), 1.0)          # sum Q = 10 << sum P = 50
    assert losses.mass_balance_penalty(compliant, prcp, valid).item() == 0.0

    violating = torch.full((2, 10), 8.0)          # sum Q = 80 > sum P = 50
    pen = losses.mass_balance_penalty(violating, prcp, valid).item()
    assert pen > 0
    assert pen == pytest.approx((80.0 - 50.0) / 50.0, rel=1e-5)


def test_recession_penalty_fires_only_on_a_dry_cold_rise():
    valid = torch.ones(1, 5, dtype=torch.bool)
    dry = torch.zeros(1, 5)
    cold = torch.full((1, 5), -5.0)

    receding = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    assert losses.recession_penalty(receding, dry, cold, valid, 1.0).item() == 0.0

    rising = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    assert losses.recession_penalty(rising, dry, cold, valid, 1.0).item() > 0

    # Warm and dry: a rise is legitimate snowmelt, so it must NOT be penalized.
    warm = torch.full((1, 5), 5.0)
    assert losses.recession_penalty(rising, dry, warm, valid, 1.0).item() == 0.0

    # Wet and cold: precipitation is a water source, so no penalty either.
    wet = torch.full((1, 5), 3.0)
    assert losses.recession_penalty(rising, wet, cold, valid, 1.0).item() == 0.0


def test_penalties_are_absent_from_non_penalty_configs(batch, basin_var):
    bv = basin_var[batch["basin_idx"].long()].float()
    for name in ("lstm_f", "lstm_a", "lstm_a2"):
        m = lstm.build(name, seed=0)
        out = losses.total_loss(_run(m, batch), batch, bv, q_std=2.742,
                               penalties=m.config.penalties,
                               lambda_mb=1e3, lambda_rec=1e3)
        assert out["mb"].item() == 0.0 and out["rec"].item() == 0.0
        assert out["loss"].item() == pytest.approx(out["nse"].item())


def test_lambda_zero_reproduces_the_plain_nse_loss(batch, basin_var):
    m = lstm.build("lstm_c", seed=0)
    bv = basin_var[batch["basin_idx"].long()].float()
    y_hat = _run(m, batch)
    a = losses.total_loss(y_hat, batch, bv, q_std=2.742, penalties=True,
                          lambda_mb=0.0, lambda_rec=0.0)
    assert a["loss"].item() == pytest.approx(a["nse"].item())


def test_loss_ignores_invalid_positions(batch, basin_var):
    """Warm-up and missing targets must not enter the loss."""
    bv = basin_var[batch["basin_idx"].long()].float()
    m = lstm.build("lstm_a2", seed=0).eval()
    y_hat = _run(m, batch).detach()

    b2 = dict(batch)
    b2["y"] = batch["y"].clone()
    b2["y"][:, :90] = 1e6  # garbage inside the warm-up region only
    a = losses.nse_loss(y_hat, batch["y"].float(), batch["y_valid"], bv)
    b = losses.nse_loss(y_hat, b2["y"].float(), batch["y_valid"], bv)
    assert a.item() == pytest.approx(b.item())
