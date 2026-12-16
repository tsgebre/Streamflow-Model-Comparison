# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""`hybrid_b` structural tests (T-006). Every §(f)/§(g) guarantee is failable here:
each structural claim has a companion test that injects the corresponding defect and
proves the probe rejects it — the T-004/T-005 lesson that a test which cannot fail
establishes nothing.

The load-bearing pair is `test_full_mask_bit_identity` (design.md §g falsifiable
guarantee, bit-identical predictions under arbitrary AR values at p = 1.0) and
`test_full_mask_has_no_grad_edge_from_q_ar` (no graph edge, not merely zero gradient).

Mass-balance tolerance: the residual identity is exact in real arithmetic; in float32
it holds up to accumulation error, which scales with storage magnitude (ulp(1000 mm)
≈ 1.2e-4). TOL_MM below is a derived-safe ceiling. The first executed run must record
the achieved max residual printed by `test_mass_balance_residual_closes_on_real_data`
and pin the tolerance just above it (task T-006, deliverable 3).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import losses
from data import pipeline
from models import hybrid, lstm

torch.use_deterministic_algorithms(True)

# Pinned mass-balance tolerance, mm/day, float32 forward (T-024 execution):
# measured max |resid| on real cached data = 3.420e-05 mm; pinned at 2x that
# per Architect ruling. 6.840e-05 < 1e-4, so no erratum A11 is triggered (the
# ruling's threshold is on the PIN exceeding 1e-4, not on the interim ceiling).
TOL_MM = 6.84e-05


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


@pytest.fixture(scope="module")
def q_stats(bundle):
    from data.normalize import Normalizer
    n = Normalizer.from_dict(bundle["norm"])
    return n.q_mean, n.q_std


def _t(batch, key):
    return batch[key].float() if batch[key].dtype != torch.bool else batch[key]


def _raw(batch):
    return {"prcp_raw": _t(batch, "prcp_raw"), "tmean_raw": _t(batch, "tmean_raw"),
            "pet_raw": _t(batch, "pet_raw")}


def _build(q_stats, seed=0, cls=hybrid.HybridB):
    q_mean, q_std = q_stats
    torch.manual_seed(seed)
    return cls(q_mean, q_std)


def _synthetic(n, L, prcp, tmean, pet, seed=0):
    """Adversarial/synthetic forcing batch: constants or tensors, physical units."""
    g = torch.Generator().manual_seed(seed)
    full = lambda v: (v.float() if torch.is_tensor(v)
                      else torch.full((n, L), float(v)))
    return {
        "x": torch.randn(n, L, lstm.N_DYNAMIC, generator=g),
        "s": torch.randn(n, lstm.N_STATIC, generator=g),
        "prcp_raw": full(prcp), "tmean_raw": full(tmean), "pet_raw": full(pet),
    }


def _recompute_resid_f64(diag):
    """Independent float64 recomputation of the §(f) residual from the trace.

    resid_t = ΔS_t − P_t + ET_total_t + Q_raw_t, with ΔS measured against the A10
    zero initial states. Deliberately does NOT reuse the model's own `resid` output.
    """
    total = (diag["s_snow"] + diag["s_soil"] + diag["s_gw"]).double()
    prev = torch.cat([torch.zeros_like(total[:, :1]), total[:, :-1]], dim=1)
    return (total - prev - diag["p_used"].double()
            + (diag["et_soil"] + diag["sublimation"]).double()
            + diag["q_raw"].double())


# --------------------------------------------------------------------------- #
# 0. Structure
# --------------------------------------------------------------------------- #


def test_encoder_input_is_18_channels(q_stats):
    """More load-bearing than the invariance loop: an AR channel wired into the
    encoder with zero weights passes a value probe but cannot hide the channel count."""
    m = _build(q_stats)
    assert m.config.input_size == 18
    assert m.lstm.input_size == 18
    assert m.head.out_features == hybrid.N_HEAD_OUT == 17


def test_requires_raw_forcings(batch, q_stats):
    m = _build(q_stats).eval()
    with pytest.raises(ValueError, match="requires prcp_raw"):
        m(_t(batch, "x"), _t(batch, "s"))


def test_bound_operator_properties():
    g = torch.Generator().manual_seed(7)
    d = torch.rand(4096, generator=g) * 1e4
    a = torch.rand(4096, generator=g) * 1e3
    out = hybrid.bound(d, a)
    assert torch.isfinite(out).all()
    assert (out >= 0).all() and (out <= a).all()
    assert torch.equal(hybrid.bound(torch.zeros(8), a[:8]), torch.zeros(8))
    assert (hybrid.bound(d[:8], torch.zeros(8)) == 0).all()
    # Monotone in the demand: more demand never extracts less (1-ulp slack: exp is
    # correctly rounded per element, not guaranteed jointly monotone in float32).
    assert (hybrid.bound(d * 2.0, a) >= out - 1e-6).all()


def test_routing_weights_are_a_simplex(batch, q_stats):
    m = _build(q_stats).eval()
    p = m.emit_parameters(_t(batch, "x"), _t(batch, "s"))
    w = p["w"]
    assert w.shape[-1] == hybrid.ROUTE_LEN
    assert (w >= 0).all()
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-6)
    for name, (lo, hi) in (("f_melt", (0, 10)), ("k_et", (0, 1)),
                           ("k_quick", (0, 1)), ("beta", (1, 5)),
                           ("k_perc", (0, 1)), ("k_base", (0.001, 0.2)),
                           ("k_sub", (0, 0.5)), ("s_soil_max", (50, 1000)),
                           ("gamma", (0, 1))):
        v = p[name]
        # 1e-6 slack: the ranges are open intervals enforced by sigmoid/tanh; at
        # float32 saturation the endpoint itself is reachable, which is the A10.6
        # note, not a defect.
        assert (v >= lo - 1e-6).all() and (v <= hi + 1e-6).all(), (
            f"{name} out of ({lo}, {hi})")
    assert (p["t_thr"].abs() <= 3.0).all()


# --------------------------------------------------------------------------- #
# 1. Mass balance (§f closed-form residual; §g honest accounting)
# --------------------------------------------------------------------------- #


def test_mass_balance_residual_closes_on_real_data(batch, q_stats):
    """Full 270-step rollout on real cached windows, assimilation inactive
    (mask_flag = 1 everywhere): resid_t = 0 to float32 accumulation error.

    dtype: forward runs in float32; the residual is recomputed here in float64 from
    the returned trace, so the measured value is the forward pass's own closure
    error, not this test's summation error.
    """
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    mask_all = torch.ones(n, L, dtype=torch.bool)
    q, diag = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"), mask_all,
                **_raw(batch), return_diagnostics=True)
    assert q.dtype == torch.float32

    resid = _recompute_resid_f64(diag)
    achieved = float(resid.abs().max())
    print(f"\nmass-balance max |resid| on real data (float32 forward): "
          f"{achieved:.3e} mm  [pinned tolerance {TOL_MM:.0e}]")
    assert achieved < TOL_MM, f"budget does not close: max |resid| = {achieved:.3e}"
    # The model's own resid bookkeeping must agree with the independent recomputation.
    assert float((diag["resid"].double() - resid).abs().max()) < TOL_MM
    # Assimilation was inactive, so no mass was injected.
    assert float(diag["delta"].abs().max()) == 0.0


def test_mass_balance_residual_equals_delta_when_assimilating(batch, q_stats):
    """§(g): when the correction fires, resid_t = δ_t — injected mass is accounted,
    not hidden. Checked as resid − δ = 0 within the same float tolerance."""
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    mask_none = torch.zeros(n, L, dtype=torch.bool)
    _, diag = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"), mask_none,
                **_raw(batch), return_diagnostics=True)
    assert float(diag["delta"].abs().max()) > 0.0, "assimilation never fired"
    resid = _recompute_resid_f64(diag)
    gap = (resid - diag["delta"].double()).abs()
    assert float(gap.max()) < TOL_MM


class SnowForgetsSublimation(hybrid.HybridB):
    """The injected defect: sublimated water leaves as ET_total but STAYS in the
    pack — the double-counting class amendment A5 exists to prevent."""

    def _snow_step(self, s_snow, p_snow, temp, pet, f_melt, k_sub):
        s_avail = s_snow + p_snow
        melt = hybrid.bound(f_melt * torch.relu(temp), s_avail)
        sub = hybrid.bound(k_sub * pet, s_avail - melt)
        s_snow_next = s_avail - melt          # BUG: sub not removed from storage
        pet_rem = torch.relu(pet - sub)
        return s_snow_next, melt, sub, pet_rem


def test_mass_balance_test_fails_on_a_broken_budget(q_stats):
    """The §(f) residual test has teeth: a double-counted sublimation budget is
    rejected by orders of magnitude, on forcing engineered to keep sublimation
    active (cold, snowing, positive PET)."""
    b = _synthetic(4, 270, prcp=5.0, tmean=-10.0, pet=3.0)
    kwargs = dict(prcp_raw=b["prcp_raw"], tmean_raw=b["tmean_raw"],
                  pet_raw=b["pet_raw"], return_diagnostics=True)

    # This forcing accumulates ~1150 mm of snowpack over 270 days (persistent
    # snow, no melt) -- an order of magnitude larger than real-cache storages,
    # so its float32 accumulation error legitimately exceeds the real-data
    # TOL_MM (ulp scales with storage magnitude, per the Architect's ruling).
    # Pinned separately from real output (T-024 execution), same 2x-measured
    # principle: measured good-model max |resid| = 2.5844e-04 mm.
    broken_budget_good_tol_mm = 5.17e-4
    good = _build(q_stats, cls=hybrid.HybridB).eval()
    _, diag_good = good(b["x"], b["s"], **kwargs)
    assert float(diag_good["sublimation"].abs().max()) > 0.0, (
        "forcing failed to activate sublimation; the defect would be invisible")
    assert (float(_recompute_resid_f64(diag_good).abs().max())
            < broken_budget_good_tol_mm)

    broken = _build(q_stats, cls=SnowForgetsSublimation).eval()
    _, diag_bad = broken(b["x"], b["s"], **kwargs)
    worst = float(_recompute_resid_f64(diag_bad).abs().max())
    assert worst > 1e-2, (
        f"broken budget slipped past the residual test (max |resid| = {worst:.3e})")


# --------------------------------------------------------------------------- #
# 2. State non-negativity (§f "why no state can go negative")
# --------------------------------------------------------------------------- #


def _assert_states_ok(diag, q):
    for k in ("s_snow", "s_soil", "s_gw"):
        v = diag[k]
        assert torch.isfinite(v).all(), f"{k} went non-finite"
        assert (v >= 0).all(), f"{k} went negative (min {float(v.min()):.3e})"
    assert torch.isfinite(q).all() and (q >= 0).all()


def test_states_non_negative_on_real_data(batch, q_stats):
    m = _build(q_stats).eval()
    q, diag = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"),
                batch["mask_flag"], **_raw(batch), return_diagnostics=True)
    _assert_states_ok(diag, q)


@pytest.mark.parametrize("label,n,L,prcp,tmean,pet", [
    ("monsoon", 4, 1000, 1e4, 30.0, 1e3),
    ("deep freeze, huge pack", 4, 1000, 500.0, -60.0, 50.0),
    ("hot drought", 4, 1000, 0.0, 45.0, 1e3),
    ("negative forcings (A10 clamps)", 4, 1000, -50.0, -5.0, -10.0),
])
def test_states_non_negative_under_adversarial_forcings(q_stats, label, n, L,
                                                        prcp, tmean, pet):
    """Long rollouts (1000 steps) under extreme FINITE forcings: no state ever
    negative, nothing NaN. Finite scope matches the cache guarantee pinned by
    test_forcings_are_finite_in_the_cache (T-005)."""
    m = _build(q_stats).eval()
    b = _synthetic(n, L, prcp, tmean, pet)
    q, diag = m(b["x"], b["s"], prcp_raw=b["prcp_raw"], tmean_raw=b["tmean_raw"],
                pet_raw=b["pet_raw"], return_diagnostics=True)
    _assert_states_ok(diag, q)


def test_states_non_negative_under_mixed_random_extremes(q_stats):
    g = torch.Generator().manual_seed(11)
    n, L = 4, 1000
    m = _build(q_stats).eval()
    b = _synthetic(n, L,
                   prcp=torch.randn(n, L, generator=g) * 200.0,   # signed on purpose
                   tmean=torch.randn(n, L, generator=g) * 40.0,
                   pet=torch.randn(n, L, generator=g) * 30.0)
    q, diag = m(b["x"], b["s"], prcp_raw=b["prcp_raw"], tmean_raw=b["tmean_raw"],
                pet_raw=b["pet_raw"], return_diagnostics=True)
    _assert_states_ok(diag, q)


def test_et_total_never_exceeds_pet(batch, q_stats):
    """Amendment A5's whole point: one energy budget. ET_soil + SUB <= PET (clamped),
    checked per timestep on real data."""
    m = _build(q_stats).eval()
    _, diag = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"),
                batch["mask_flag"], **_raw(batch), return_diagnostics=True)
    et_total = diag["et_soil"] + diag["sublimation"]
    excess = (et_total - diag["pet_used"]).max()
    assert float(excess) <= 1e-5, f"ET_total exceeds PET by {float(excess):.3e} mm"


# --------------------------------------------------------------------------- #
# 3. The §(g) structural guarantee: bit-identity at full masking
# --------------------------------------------------------------------------- #


def _full_mask_invariance_probe(model, batch):
    """With mask_flag = 1 everywhere, predictions must be BIT-identical when q_ar is
    replaced by arbitrary values — including NaN and ±inf (design.md §g). torch.equal,
    never allclose: a 1e-12 leak is a leak. Runs in eval() and train() modes — the
    train-mode-only leak class was found by TESTER in T-005."""
    n, L = batch["q_ar"].shape
    mask_all = torch.ones(n, L, dtype=torch.bool)
    raw = _raw(batch)
    g = torch.Generator().manual_seed(1234)
    variants = (
        ("zeros", torch.zeros(n, L)),
        ("huge", torch.full((n, L), 1e9)),
        ("negative", torch.full((n, L), -1e9)),
        ("nan", torch.full((n, L), float("nan"))),
        ("posinf", torch.full((n, L), float("inf"))),
        ("neginf", torch.full((n, L), float("-inf"))),
        ("noise", torch.randn(n, L, generator=g) * 100.0),
        ("the_target", batch["y"].float()),
    )
    for mode in (False, True):
        model.train(mode)
        tag = "train" if mode else "eval"
        base = model(_t(batch, "x"), _t(batch, "s"), **raw).detach()
        for label, ar in variants:
            got = model(_t(batch, "x"), _t(batch, "s"), ar, mask_all,
                        **raw).detach()
            assert torch.equal(base, got), (
                f"hybrid_b output changed in {tag} mode with AR={label}")
    model.eval()
    return True


def test_full_mask_bit_identity(batch, q_stats):
    assert _full_mask_invariance_probe(_build(q_stats).eval(), batch)


def test_full_mask_has_no_grad_edge_from_q_ar(batch, q_stats):
    """Not merely zero gradient: autograd must see NO edge from q_ar to the output
    (the T-005 `grad is None` pattern). §(g): at p = 1.0 the AR observation has no
    computational path to the output."""
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    ar = torch.zeros(n, L).requires_grad_(True)
    out = m(_t(batch, "x"), _t(batch, "s"), ar,
            torch.ones(n, L, dtype=torch.bool), **_raw(batch))
    (grad,) = torch.autograd.grad(out.sum(), ar, allow_unused=True,
                                  materialize_grads=False)
    assert grad is None, "q_ar has a graph edge into hybrid_b's output at p = 1.0"


class ArIntoEncoder(hybrid.HybridB):
    """The forbidden wiring §(g) warns about: the AR value reaches the encoder, so
    masking merely substitutes a fill value and the parameters still see the AR
    pathway. Any such change 'must be treated as a different model, not a bug fix'."""

    def assemble_encoder_inputs(self, x, s, q_ar=None, mask_flag=None):
        base = super().assemble_encoder_inputs(x, s)
        if q_ar is None:
            return base
        leaked = base.clone()
        leaked[..., 0] = leaked[..., 0] + torch.nan_to_num(q_ar, nan=0.0,
                                                           posinf=0.0, neginf=0.0)
        return leaked


def test_bit_identity_probe_fails_on_an_encoder_leak(batch, q_stats):
    m = _build(q_stats, cls=ArIntoEncoder).eval()
    with pytest.raises(AssertionError, match="hybrid_b output changed"):
        _full_mask_invariance_probe(m, batch)


def test_grad_edge_probe_fails_on_an_encoder_leak(batch, q_stats):
    """The autograd check has teeth too: the mis-wired model DOES expose an edge."""
    m = _build(q_stats, cls=ArIntoEncoder).eval()
    n, L = batch["q_ar"].shape
    ar = torch.zeros(n, L).requires_grad_(True)
    out = m(_t(batch, "x"), _t(batch, "s"), ar,
            torch.ones(n, L, dtype=torch.bool), **_raw(batch))
    (grad,) = torch.autograd.grad(out.sum(), ar, allow_unused=True,
                                  materialize_grads=False)
    assert grad is not None


# --------------------------------------------------------------------------- #
# 4. Assimilation: activates when unmasked, bounded, total on garbage
# --------------------------------------------------------------------------- #


def test_assimilation_changes_predictions_when_unmasked(batch, q_stats):
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    mask_none = torch.zeros(n, L, dtype=torch.bool)
    raw = _raw(batch)
    with_obs = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"), mask_none,
                 **raw).detach()
    without = m(_t(batch, "x"), _t(batch, "s"), **raw).detach()
    assert not torch.equal(with_obs, without), "assimilation is inert"
    # And the observation VALUE matters, not just the gate being open.
    shifted = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar") + 1.0, mask_none,
                **raw).detach()
    assert not torch.equal(with_obs, shifted)


@pytest.mark.parametrize("extreme", [1e9, -1e9])
def test_assimilation_correction_respects_its_bound(batch, q_stats, extreme):
    """A case constructed AT the bound: |q_obs| huge saturates tanh to exactly ±1 in
    float32, so δ_t = ±γ_t·S_gw_t exactly — the §(g) supremum. The corrected storage
    must remain ≥ 0 (float32 note in A10.6: equality with the bound is reachable at
    saturation, so the guarantee is non-negativity, not strict positivity)."""
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    mask_none = torch.zeros(n, L, dtype=torch.bool)
    ar = torch.full((n, L), float(extreme))
    _, diag = m(_t(batch, "x"), _t(batch, "s"), ar, mask_none,
                **_raw(batch), return_diagnostics=True)
    assert float(diag["delta"].abs().max()) > 0.0
    # |δ| never exceeds the pre-correction storage...
    assert (diag["delta"].abs() <= diag["s_gw_pre"]).all()
    # ...and equals γ·S_gw_pre exactly at saturation (t = 0 has δ_0 = 0 by A10).
    gamma = m.emit_parameters(_t(batch, "x"), _t(batch, "s"))["gamma"]
    expected = gamma[:, 1:] * diag["s_gw_pre"][:, 1:]
    assert torch.equal(diag["delta"][:, 1:].abs(), expected)
    assert torch.equal(diag["delta"][:, :1], torch.zeros(n, 1))
    _assert_states_ok(diag, torch.zeros(1))


def test_non_finite_unmasked_observation_is_treated_as_absent(batch, q_stats):
    """A10.5, pinned: mask says 'observed' but the value is NaN/±inf -> the gate
    treats the observation as absent. δ = 0 at those positions, nothing NaN anywhere,
    and the output is bit-identical to explicitly masking those positions."""
    m = _build(q_stats).eval()
    n, L = batch["q_ar"].shape
    mask_none = torch.zeros(n, L, dtype=torch.bool)
    raw = _raw(batch)

    for bad in (float("nan"), float("inf"), float("-inf")):
        # Garbage at even positions, real observations at odd positions.
        ar_garbage = _t(batch, "q_ar").clone()
        ar_garbage[:, 0::2] = bad
        got = m(_t(batch, "x"), _t(batch, "s"), ar_garbage, mask_none, **raw)
        assert torch.isfinite(got).all(), f"{bad} propagated to the output"

        ar_masked = _t(batch, "q_ar").clone()
        ar_masked[:, 0::2] = 0.0
        mask_even = torch.zeros(n, L, dtype=torch.bool)
        mask_even[:, 0::2] = True
        want = m(_t(batch, "x"), _t(batch, "s"), ar_masked, mask_even, **raw)
        assert torch.equal(got.detach(), want.detach()), (
            f"unmasked {bad} observation not treated as absent")

    # All observations garbage -> identical to running with no AR channel at all.
    ar_all_nan = torch.full((n, L), float("nan"))
    got = m(_t(batch, "x"), _t(batch, "s"), ar_all_nan, mask_none, **raw)
    base = m(_t(batch, "x"), _t(batch, "s"), **raw)
    assert torch.equal(got.detach(), base.detach())


# --------------------------------------------------------------------------- #
# 5. Gradient health through the 270-step recursion
# --------------------------------------------------------------------------- #


def test_every_parameter_gets_a_finite_gradient_through_the_recursion(
        batch, basin_var, q_stats):
    """Backward through the full 270-step loop on real data: every parameter gets a
    finite, non-zero gradient, and the max gradient norm is reported (exploding-
    gradient check for the T-007 training loop)."""
    m = _build(q_stats)
    n, L = batch["q_ar"].shape
    y_hat = m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"),
              torch.zeros(n, L, dtype=torch.bool), **_raw(batch))
    bv = basin_var[batch["basin_idx"].long()].float()
    out = losses.total_loss(y_hat, batch, bv, q_std=2.742, penalties=False)
    out["loss"].backward()

    max_norm = 0.0
    for pname, p in m.named_parameters():
        assert p.grad is not None, f"{pname} has no gradient"
        assert torch.isfinite(p.grad).all(), f"{pname} gradient not finite"
        assert p.grad.abs().sum() > 0, f"{pname} gradient identically zero"
        max_norm = max(max_norm, float(p.grad.norm()))
    print(f"\nhybrid_b max per-parameter grad norm over 270 steps: {max_norm:.4e}")
    assert torch.isfinite(out["loss"]).all()


# --------------------------------------------------------------------------- #
# 6. Determinism and tiny-overfit
# --------------------------------------------------------------------------- #


def test_same_seed_same_output_bitwise(batch, q_stats):
    def one(seed):
        m = _build(q_stats, seed=seed).eval()
        return m(_t(batch, "x"), _t(batch, "s"), _t(batch, "q_ar"),
                 batch["mask_flag"], **_raw(batch)).detach()

    assert torch.equal(one(0), one(0))
    assert not torch.equal(one(0), one(1))


def test_tiny_overfit_drives_the_loss_down(bundle, basin_var, q_stats):
    """Same protocol and threshold as the T-005 table (8 windows, Adam lr 1e-2,
    150 steps, loss must at least halve); endpoints printed for the report."""
    rows = np.arange(8)
    raw_np = pipeline.extract_windows(bundle, "train", rows=rows)
    b = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
         for k, v in raw_np.items()}
    m = _build(q_stats)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    bv = basin_var[b["basin_idx"].long()].float()

    first = last = None
    for step in range(150):
        opt.zero_grad()
        y_hat = m(_t(b, "x"), _t(b, "s"), _t(b, "q_ar"), b["mask_flag"], **_raw(b))
        out = losses.total_loss(y_hat, b, bv, q_std=2.742, penalties=False)
        out["loss"].backward()
        opt.step()
        if step == 0:
            first = out["loss"].item()
        last = out["loss"].item()

    print(f"\nhybrid_b tiny-overfit: first {first:.4f} -> last {last:.4f}")
    assert last < 0.5 * first, f"hybrid_b: loss {first:.4f} -> {last:.4f}, not learning"


# --------------------------------------------------------------------------- #
# 7. Pipeline support the bucket depends on
# --------------------------------------------------------------------------- #


def test_pet_raw_matches_the_unnormalized_pet_channel(bundle):
    rows = np.arange(4)
    out = pipeline.extract_windows(bundle, "train", rows=rows)
    fi = bundle["dynamic_features"].index("pet")
    for i in range(len(rows)):
        b, s = int(out["basin_idx"][i]), int(out["start_idx"][i])
        want = bundle["dynamic"][b, s:s + bundle["seq_len"], fi].astype(np.float32)
        assert np.array_equal(out["pet_raw"][i], want)
