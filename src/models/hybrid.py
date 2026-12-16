# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""`hybrid_b` — mass-conserving bucket cascade (docs/design.md §f, §g, A2, A5, A10).

An `nn.LSTM` encoder (1 layer, hidden 64) runs over forcings + statics ONLY and emits
per-timestep bucket parameters through a linear head with bounding activations. The
AR observation NEVER enters the encoder: it acts solely as the bounded groundwater
correction of §(g), gated by the mask flag. That is what makes robustness to AR loss
structural rather than learned, and it is the property `tests/test_hybrid.py` proves
bit-exactly (design.md:§g falsifiable guarantee).

The bucket recursion is a Python loop over the 270 timesteps operating on `(batch,)`
tensors — vectorized over the batch, never per-sample or per-basin (§f).

Structural guarantees, each with a failable test:
  * mass balance:   resid_t ≡ 0 whenever assimilation is inactive; resid_t = δ_t when
                    it is active (§g honest accounting);
  * non-negativity: S_snow, S_soil, S_gw ≥ 0 for any finite forcings (A10 clamps make
                    this unconditional);
  * mask-invariance: with mask_flag = 1 everywhere the forward pass never references
                    q_ar at all — no graph edge, not merely a zero gradient — so
                    predictions are bit-identical under arbitrary AR values including
                    NaN and ±inf (design.md §g);
  * energy budget:  ET_soil draws only on relu(PET − SUB), so ET_total ≤ PET (A5).

Boundary conditions follow amendment A10: zero initial states (the 90-day warm-up
spins them up), zero-padded routing lags at t < 6, relu-clamped P and PET demands,
δ_0 = 0, and a non-finite unmasked observation treated as absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .lstm import HIDDEN, N_DYNAMIC, N_LAYERS, N_STATIC

TAU = 1.0          # rain/snow smoothing width, degC (§f, fixed)
BOUND_EPS = 1e-6   # mm; the ε of the BOUND operator (§f)
ROUTE_LEN = 7      # routing kernel length L (§f)
RATIO_FLOOR = 1e-8  # quickflow exponent guard (A10.4)

# Per-timestep emitted parameters, in head-output order (§f table).
PARAM_NAMES = ("t_thr", "f_melt", "k_et", "k_quick", "beta", "k_perc", "k_base",
               "k_sub", "s_soil_max", "gamma")
N_HEAD_OUT = len(PARAM_NAMES) + ROUTE_LEN  # 10 scalars + 7 routing logits = 17


@dataclass(frozen=True)
class HybridConfig:
    """Mirrors lstm.Config's fields so shared harness code can introspect it."""
    name: str = "hybrid_b"
    use_ar: bool = True      # via §(g) assimilation ONLY — never the encoder
    augment: bool = True     # amendment A6: trained with masking augmentation
    penalties: bool = False  # mass balance is structural here, not a penalty

    @property
    def input_size(self) -> int:
        """ENCODER input size: forcings + statics, no AR, no mask flag (§g)."""
        return N_DYNAMIC + N_STATIC


def bound(d: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """BOUND(d, a) = a·(1 − exp(−d/(a+ε))), the §(f) bounding operator.

    Preconditions d ≥ 0, a ≥ 0 hold at every call site (A10 clamps the raw inputs).
    The exponent is then ≤ 0 so exp cannot overflow, 0 ≤ BOUND ≤ a in float32, and
    a → 0 gives 0 with no NaN path.
    """
    return a * (1.0 - torch.exp(-d / (a + BOUND_EPS)))


class HybridB(nn.Module):
    """LSTM-parameterized snow → soil → groundwater cascade with AR assimilation."""

    def __init__(self, q_mean: float, q_std: float,
                 hidden: int = HIDDEN, n_layers: int = N_LAYERS):
        super().__init__()
        self.config = HybridConfig()
        self.lstm = nn.LSTM(self.config.input_size, hidden, num_layers=n_layers,
                            batch_first=True)
        self.head = nn.Linear(hidden, N_HEAD_OUT)
        # Train-split discharge statistics (§b), needed to standardize the routed
        # prediction so the §(g) innovation is computed in the q_ar channel's space.
        self.register_buffer("q_mean", torch.tensor(float(q_mean)))
        self.register_buffer("q_std", torch.tensor(float(q_std)))

    # ------------------------------------------------------------------ #
    # Encoder
    # ------------------------------------------------------------------ #

    def assemble_encoder_inputs(self, x: torch.Tensor, s: torch.Tensor,
                                q_ar: torch.Tensor | None = None,
                                mask_flag: torch.Tensor | None = None) -> torch.Tensor:
        """Build the (B, L, 18) encoder input from forcings + statics ONLY.

        `q_ar` and `mask_flag` are accepted and IGNORED by construction — the same
        contract as lstm_f's input assembly. They appear in the signature purely so
        `tests/test_hybrid.py` can override this method to mis-wire the AR channel
        into the encoder and prove the §(g) invariance probe rejects the leak.
        """
        b, L, _ = x.shape
        return torch.cat([x, s.unsqueeze(1).expand(b, L, s.shape[-1])], dim=-1)

    def emit_parameters(self, x: torch.Tensor, s: torch.Tensor,
                        q_ar: torch.Tensor | None = None,
                        mask_flag: torch.Tensor | None = None) -> dict:
        """Per-timestep bucket parameters, each bounded by its §(f) activation."""
        inp = self.assemble_encoder_inputs(x, s, q_ar, mask_flag)
        if inp.shape[-1] != self.config.input_size:
            raise ValueError(
                f"hybrid_b: assembled {inp.shape[-1]} encoder channels, "
                f"expected {self.config.input_size}")
        out, _ = self.lstm(inp)
        z = self.head(out)                                    # (B, L, 17)
        sig = torch.sigmoid
        return {
            "t_thr": 3.0 * torch.tanh(z[..., 0]),             # (−3, 3) degC
            "f_melt": 10.0 * sig(z[..., 1]),                  # (0, 10) mm/degC/d
            "k_et": sig(z[..., 2]),                           # (0, 1)
            "k_quick": sig(z[..., 3]),                        # (0, 1)
            "beta": 1.0 + 4.0 * sig(z[..., 4]),               # [1, 5)
            "k_perc": sig(z[..., 5]),                         # (0, 1)
            "k_base": 0.001 + 0.199 * sig(z[..., 6]),         # (0.001, 0.2)
            "k_sub": 0.5 * sig(z[..., 7]),                    # (0, 0.5)
            "s_soil_max": 50.0 + 950.0 * sig(z[..., 8]),      # (50, 1000) mm
            "gamma": sig(z[..., 9]),                          # (0, 1)
            "w": torch.softmax(z[..., 10:], dim=-1),          # (B, L, 7) simplex
        }

    # ------------------------------------------------------------------ #
    # Bucket physics
    # ------------------------------------------------------------------ #

    def _snow_step(self, s_snow: torch.Tensor, p_snow: torch.Tensor,
                   temp: torch.Tensor, pet: torch.Tensor,
                   f_melt: torch.Tensor, k_sub: torch.Tensor):
        """§(f) step 2: melt first, then sublimation from the remaining pack (A2),
        then the shared-PET remainder for soil ET (A5).

        Overridable so `tests/test_hybrid.py` can inject a broken budget (sublimation
        leaves the pack but is not removed from storage) and prove the mass-balance
        test fails on it.
        """
        s_avail = s_snow + p_snow
        melt = bound(f_melt * torch.relu(temp), s_avail)
        sub = bound(k_sub * pet, s_avail - melt)
        s_snow_next = s_avail - melt - sub
        pet_rem = torch.relu(pet - sub)
        return s_snow_next, melt, sub, pet_rem

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(self, x: torch.Tensor, s: torch.Tensor,
                q_ar: torch.Tensor | None = None,
                mask_flag: torch.Tensor | None = None, *,
                prcp_raw: torch.Tensor | None = None,
                tmean_raw: torch.Tensor | None = None,
                pet_raw: torch.Tensor | None = None,
                return_diagnostics: bool = False):
        """Routed discharge (B, L) in mm/day; optionally the full water-budget trace.

        x, s            standardized forcings and statics (encoder inputs);
        q_ar, mask_flag the §(e) AR pair — used ONLY by the §(g) assimilation gate;
        prcp_raw, tmean_raw, pet_raw
                        physical-unit forcings driving the bucket (mm/day, degC,
                        mm/day). Required: the budget is meaningless on standardized
                        values.
        """
        if prcp_raw is None or tmean_raw is None or pet_raw is None:
            raise ValueError("hybrid_b requires prcp_raw, tmean_raw and pet_raw")
        if (q_ar is None) != (mask_flag is None):
            raise ValueError(
                "q_ar and mask_flag must be provided together (§e: the AR channel "
                "is always the value/flag pair)")
        b, L, _ = x.shape

        params = self.emit_parameters(x, s, q_ar, mask_flag)
        p_all = torch.relu(prcp_raw)     # A10.3: demand-side clamps; inert on the
        pet_all = torch.relu(pet_raw)    # cached data, unconditional otherwise
        t_all = tmean_raw

        # §(g), made literal: when every position is masked (or no AR channel is
        # supplied) the forward pass must have NO computational path from q_ar to the
        # output — a property of the graph, not a zero gradient. So q_ar is simply
        # never referenced. This is the p = 1.0 regime of the primary contrast.
        assimilating = (
            q_ar is not None and mask_flag is not None
            and not bool(mask_flag.all())
        )
        if assimilating:
            # A10.5: a non-finite unmasked observation is treated as absent. The
            # where() also keeps NaN out of tanh AND out of the backward graph.
            absent = mask_flag.bool() | ~torch.isfinite(q_ar)
            zero_bl = torch.zeros((), dtype=x.dtype, device=x.device)
            q_obs = torch.where(absent, zero_bl, q_ar)

        zero = x.new_zeros(b)
        s_snow, s_soil, s_gw = zero, zero, zero
        recent = [zero] * ROUTE_LEN          # recent[l] = Q_raw_{t-l}; zeros (A10.2)
        qhat_prev_norm = zero

        q_out, diag = [], {k: [] for k in (
            "q_raw", "s_snow", "s_soil", "s_gw", "s_gw_pre", "delta",
            "et_soil", "sublimation", "melt", "resid")}

        for t in range(L):
            p, temp, pet = p_all[:, t], t_all[:, t], pet_all[:, t]
            stored_before = s_snow + s_soil + s_gw
            s_gw_pre = s_gw

            # -- §(g) assimilation: bounded state correction, before the day's budget
            if assimilating and t > 0:
                a_t = absent[:, t]
                inn = torch.where(a_t, zero, q_obs[:, t] - qhat_prev_norm)
                delta = torch.where(
                    a_t, zero, params["gamma"][:, t] * torch.tanh(inn) * s_gw)
                s_gw = s_gw + delta
            else:
                delta = zero                                   # δ_0 = 0 (A10.5)

            # -- §(f) 1: rain/snow partition (sums exactly to p)
            f_snow = torch.sigmoid((params["t_thr"][:, t] - temp) / TAU)
            p_snow = f_snow * p
            p_rain = p - p_snow

            # -- §(f) 2: snow bucket (A2 sublimation, A5 shared PET budget)
            s_snow, melt, sub, pet_rem = self._snow_step(
                s_snow, p_snow, temp, pet,
                params["f_melt"][:, t], params["k_sub"][:, t])

            # -- §(f) 3-4: soil input, saturation excess, partial-area quickflow
            avail = s_soil + p_rain + melt
            smax = params["s_soil_max"][:, t]
            spill = torch.relu(avail - smax)
            r = avail - spill
            # A10.4: floor keeps d/d(beta) finite at r = 0; the 1.0 cap makes
            # ratio <= 1 exact in float32 (analytically true, but r = avail - spill
            # can exceed smax by one rounding step), so qp <= r holds bit-exactly.
            ratio = (r / smax).clamp(min=RATIO_FLOOR, max=1.0)
            qp = params["k_quick"][:, t] * ratio.pow(params["beta"][:, t]) * r
            q_quick = spill + qp
            w_soil = r - qp

            # -- §(f) 5-6: ET bounded by remaining soil water, then percolation
            et = bound(params["k_et"][:, t] * pet_rem * (w_soil / smax), w_soil)
            u = w_soil - et
            perc = params["k_perc"][:, t] * u
            s_soil = u - perc

            # -- §(f) 7: groundwater and baseflow
            g = s_gw + perc
            q_base = params["k_base"][:, t] * g
            s_gw = g - q_base
            q_raw = q_quick + q_base

            # -- §(f) 8: mass-preserving routing over the last 7 raw values
            recent = [q_raw] + recent[:-1]
            q_hat = (params["w"][:, t] * torch.stack(recent, dim=1)).sum(dim=1)
            qhat_prev_norm = (q_hat - self.q_mean) / self.q_std
            q_out.append(q_hat)

            # -- §(f)/§(g) bookkeeping: resid_t = δ_t when assimilation fired, else 0
            resid = ((s_snow + s_soil + s_gw) - stored_before
                     - p + (et + sub) + q_raw)
            for key, val in (("q_raw", q_raw), ("s_snow", s_snow),
                             ("s_soil", s_soil), ("s_gw", s_gw),
                             ("s_gw_pre", s_gw_pre), ("delta", delta),
                             ("et_soil", et), ("sublimation", sub),
                             ("melt", melt), ("resid", resid)):
                diag[key].append(val)

        q = torch.stack(q_out, dim=1)
        if not return_diagnostics:
            return q
        out = {k: torch.stack(v, dim=1) for k, v in diag.items()}
        out["p_used"] = p_all
        out["pet_used"] = pet_all
        return q, out


def build(q_mean: float, q_std: float, seed: int | None = None, **kw) -> HybridB:
    if seed is not None:
        torch.manual_seed(seed)
    return HybridB(q_mean, q_std, **kw)


def build_from_bundle(bundle: dict, seed: int | None = None, **kw) -> HybridB:
    """Convenience constructor pulling the §(b) train-split q statistics."""
    from data.normalize import Normalizer

    norm = Normalizer.from_dict(bundle["norm"])
    return build(norm.q_mean, norm.q_std, seed=seed, **kw)
