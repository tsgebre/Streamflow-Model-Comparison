# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""The shared LSTM implementation (docs/design.md §d, §h, §i).

One class, four configurations selected by flags — so `lstm_f`, `lstm_a`, `lstm_a2` and
`lstm_c` cannot drift apart architecturally:

  lstm_f   forcings + statics only. The AR and mask channels are NOT WIRED: input
           dimension is 18, and `q_ar` never enters the computation graph.
  lstm_a   + AR + mask flag (20 channels), no masking augmentation, no penalties.
  lstm_a2  = lstm_a + masking augmentation during training.
  lstm_c   = lstm_a2 + physics penalties (amendment A6: identical augmentation, so
           the lstm_c - lstm_a2 contrast isolates the penalties).

`lstm_a2` and `lstm_c` are the SAME network with the same inputs and the same
augmentation; only `src/losses.py` differs between them. `CONFIGS` below is the single
place that encodes this, and `config_diff_report()` proves it programmatically.

Output head is `softplus`, so discharge is non-negative by construction for every
configuration — non-negativity is deliberately not a differentiator (§d).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

N_DYNAMIC = 8
N_STATIC = 10
HIDDEN = 64
N_LAYERS = 1


# --------------------------------------------------------------------------- #
# ARCHITECT RULING (T-006): lstm_a's mask-flag input weight is zero-initialized.
#
# `lstm_a` has augment=False, so mask_flag is False at EVERY training position (TESTER
# sampled 1,728,000 train AR positions: 0 with mask_flag=True). Column 19 of
# `lstm.weight_ih_l0` therefore keeps its initialization -- measured
# max|dW[:, 19]| = 0.0 after 100 unmasked steps -- yet the channel is active at
# evaluation for every p > 0. Under random init, flipping only mask_flag 0 -> 1 shifted
# lstm_a's predictions by a mean of 0.0803 mm/day of pure, seed-dependent
# initialization noise, and that noise lands inside a pre-registered contrast:
# secondary family member 3 is `hybrid_b - lstm_a` at p = 1.0, where every position has
# mask_flag = 1. A reported degradation curve must not contain a seed-lottery term.
#
# The ruling: zero the column at construction, so an unseen flag contributes exactly
# nothing. "A model that never learned what masking means" responds to the flag with
# exactly nothing, not with random weights. It affects ONLY lstm_a (lstm_a2/lstm_c
# train the weight normally, measured gradient 1.7e-02).
#
# The False branch is retained solely so tests can exercise the pre-ruling behaviour
# via monkeypatch; it must never be flipped for a run.
# --------------------------------------------------------------------------- #
ZERO_INIT_UNTRAINED_MASK_WEIGHT = True


@dataclass(frozen=True)
class Config:
    name: str
    use_ar: bool          # wire the AR + mask-flag channels
    augment: bool         # random AR masking during training
    penalties: bool       # mass-balance + recession penalties in the loss

    @property
    def input_size(self) -> int:
        return N_DYNAMIC + N_STATIC + (2 if self.use_ar else 0)

    @property
    def mask_weight_is_trainable(self) -> bool:
        """False when the flag is wired but never nonzero during training."""
        return self.use_ar and self.augment


CONFIGS: dict[str, Config] = {
    "lstm_f": Config("lstm_f", use_ar=False, augment=False, penalties=False),
    "lstm_a": Config("lstm_a", use_ar=True, augment=False, penalties=False),
    "lstm_a2": Config("lstm_a2", use_ar=True, augment=True, penalties=False),
    "lstm_c": Config("lstm_c", use_ar=True, augment=True, penalties=True),
}

# Input-channel layout for use_ar=True configurations.
AR_CHANNEL = N_DYNAMIC + N_STATIC          # 18
MASK_FLAG_CHANNEL = N_DYNAMIC + N_STATIC + 1  # 19


class StreamflowLSTM(nn.Module):
    """1-layer LSTM over a 270-day window -> per-timestep discharge in mm/day."""

    def __init__(self, config: Config, hidden: int = HIDDEN, n_layers: int = N_LAYERS):
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(config.input_size, hidden, num_layers=n_layers,
                            batch_first=True)
        self.head = nn.Linear(hidden, 1)

        if (ZERO_INIT_UNTRAINED_MASK_WEIGHT and config.use_ar
                and not config.mask_weight_is_trainable):
            # See the note at ZERO_INIT_UNTRAINED_MASK_WEIGHT: this column receives no
            # gradient for this configuration, so leaving it random injects arbitrary
            # noise at evaluation.
            with torch.no_grad():
                self.lstm.weight_ih_l0[:, MASK_FLAG_CHANNEL].zero_()

    def assemble_inputs(self, x: torch.Tensor, s: torch.Tensor,
                        q_ar: torch.Tensor | None = None,
                        mask_flag: torch.Tensor | None = None) -> torch.Tensor:
        """Build the (B, L, input_size) tensor.

        For `use_ar=False` this method IGNORES q_ar and mask_flag entirely — they are
        not concatenated, so no gradient or value path exists from the AR channel to
        the output. `tests/test_models.py` overrides this method to mis-wire it and
        proves the invariance test then fails.
        """
        b, L, _ = x.shape
        parts = [x, s.unsqueeze(1).expand(b, L, s.shape[-1])]
        if self.config.use_ar:
            if q_ar is None or mask_flag is None:
                raise ValueError(
                    f"{self.config.name} requires q_ar and mask_flag")
            parts.append(q_ar.unsqueeze(-1))
            parts.append(mask_flag.to(x.dtype).unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def forward(self, x: torch.Tensor, s: torch.Tensor,
                q_ar: torch.Tensor | None = None,
                mask_flag: torch.Tensor | None = None) -> torch.Tensor:
        inp = self.assemble_inputs(x, s, q_ar, mask_flag)
        if inp.shape[-1] != self.config.input_size:
            raise ValueError(
                f"{self.config.name}: assembled {inp.shape[-1]} channels, "
                f"expected {self.config.input_size}")
        out, _ = self.lstm(inp)
        return nn.functional.softplus(self.head(out)).squeeze(-1)


def build(name: str, seed: int | None = None, **kw) -> StreamflowLSTM:
    if name not in CONFIGS:
        raise ValueError(f"unknown configuration {name!r}; have {sorted(CONFIGS)}")
    if seed is not None:
        torch.manual_seed(seed)
    return StreamflowLSTM(CONFIGS[name], **kw)


def config_diff_report(a: str = "lstm_a2", b: str = "lstm_c") -> dict:
    """Enumerate every field on which two configurations differ.

    Used by `tests/test_models.py` to assert that lstm_c and lstm_a2 differ ONLY in
    `penalties`, and by the T-005 report to state how that was verified.
    """
    ca, cb = CONFIGS[a], CONFIGS[b]
    fields = ("use_ar", "augment", "input_size")
    differing = [f for f in fields if getattr(ca, f) != getattr(cb, f)]
    return {
        "a": a, "b": b,
        "architecture_and_input_fields_compared": list(fields),
        "differing_fields": differing,
        "penalties": {a: ca.penalties, b: cb.penalties},
        "identical_except_penalties": differing == [],
    }


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
