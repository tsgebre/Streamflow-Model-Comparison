# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Losses and physics penalties (docs/design.md §h, §i).

  nse_loss        basin-averaged NSE loss, normalized by per-basin TRAIN discharge
                  variance so wet and dry basins contribute comparably.
  mass_balance_penalty   relu(sum Qhat - sum P) / sum P over the loss region.
  recession_penalty      relu(Qhat_t - Qhat_{t-1}) on days with P_t = 0 and T_t < 0.

Only `lstm_c` uses the penalties (`total_loss(..., penalties=True)`); `lstm_f`,
`lstm_a` and `lstm_a2` use `nse_loss` alone. lambda weights are configurable and are
NOT tuned here — they are selected on validation only (§h).

Everything is computed on the post-warm-up region via `y_valid`, which is False for the
first 90 positions and False wherever the target is unobserved. Missing targets never
contribute; they are not zero-filled into the loss.

The penalties are defined on PHYSICAL units — a mass balance in mm and a T < 0
condition in degrees — so they take `prcp_raw` and `tmean_raw`, never standardized
values.
"""

from __future__ import annotations

import numpy as np
import torch

# Added to the per-basin variance so a very flat basin cannot dominate the gradient.
# Kratzert et al. (2019) use the same guard on the basin-averaged NSE loss.
VAR_EPS = 0.1


def basin_train_variance(bundle: dict) -> np.ndarray:
    """(n_basins,) variance of train-split discharge in (mm/day)^2, NaN excluded."""
    lo, hi = bundle["split_bounds"]["train"]
    q = bundle["q"][:, lo:hi + 1]
    out = np.empty(q.shape[0], dtype=np.float64)
    for b in range(q.shape[0]):
        vals = q[b][np.isfinite(q[b])]
        if vals.size < 2:
            raise ValueError(f"basin index {b} has too few train observations")
        out[b] = vals.var()
    return out


def nse_loss(y_hat: torch.Tensor, y: torch.Tensor, valid: torch.Tensor,
             basin_var: torch.Tensor) -> torch.Tensor:
    """Basin-averaged NSE loss. Lower is better; 0 is a perfect fit.

    y_hat, y, valid : (B, L);  basin_var : (B,) per-sample train variance.
    """
    w = valid.to(y_hat.dtype)
    denom = (basin_var + VAR_EPS).unsqueeze(-1)
    sq = (y_hat - y) ** 2 / denom
    total = (sq * w).sum()
    n = w.sum()
    return total / torch.clamp(n, min=1.0)


def mass_balance_penalty(y_hat: torch.Tensor, prcp_raw: torch.Tensor,
                         valid: torch.Tensor) -> torch.Tensor:
    """relu(sum Qhat - sum P) / sum P, averaged over windows.

    Only the ceiling is penalized: storage change may be either sign over a window, so
    discharge below precipitation is physically ordinary. Normalizing by sum P makes the
    term dimensionless and comparable across basins and window wetness.
    """
    w = valid.to(y_hat.dtype)
    q_sum = (y_hat * w).sum(dim=1)
    p_sum = (prcp_raw * w).sum(dim=1)
    excess = torch.relu(q_sum - p_sum) / torch.clamp(p_sum, min=1e-6)
    return excess.mean()


def recession_penalty(y_hat: torch.Tensor, prcp_raw: torch.Tensor,
                      tmean_raw: torch.Tensor, valid: torch.Tensor,
                      q_std: float) -> torch.Tensor:
    """relu(Qhat_t - Qhat_{t-1}) on days with no water input, scaled by train q SD.

    Qualifying days require BOTH P_t = 0 and T_t < 0. The temperature condition is
    essential: on a warm dry day snowmelt is a legitimate water source and a discharge
    rise is physically correct, so penalizing it would be wrong.

    Support is thin in warm basins (measured: median 17.7% of train days, minimum 70
    days for `08101000`), which is why the qualifying-day count is reported alongside
    the rate as a metric (§j).
    """
    rise = torch.relu(y_hat[:, 1:] - y_hat[:, :-1])
    qualifies = (
        (prcp_raw[:, 1:] == 0.0)
        & (tmean_raw[:, 1:] < 0.0)
        & valid[:, 1:] & valid[:, :-1]
    ).to(y_hat.dtype)
    total = (rise * qualifies).sum() / max(q_std, 1e-6)
    return total / torch.clamp(qualifies.sum(), min=1.0)


def recession_qualifying_days(prcp_raw: torch.Tensor, tmean_raw: torch.Tensor,
                             valid: torch.Tensor) -> torch.Tensor:
    """Count of days the recession penalty is defined on, for the batch.

    Reported alongside the penalty because support is thin in warm basins (minimum 70
    train days for `08101000`). The penalty averages over the whole batch, so a batch
    with one qualifying day and a large rise yields the same magnitude as a sustained
    violation across hundreds of days: the term is scale-correct and unbiased, but
    high-variance when support is small. Log the count, do not read the rate alone.
    """
    return ((prcp_raw[:, 1:] == 0.0) & (tmean_raw[:, 1:] < 0.0)
            & valid[:, 1:] & valid[:, :-1]).sum()


def total_loss(y_hat: torch.Tensor, batch: dict, basin_var: torch.Tensor,
               q_std: float, penalties: bool = False,
               lambda_mb: float = 0.0, lambda_rec: float = 0.0) -> dict:
    """Full objective. Returns the scalar plus each component for logging."""
    y = batch["y"]
    valid = batch["y_valid"]
    nse = nse_loss(y_hat, y, valid, basin_var)
    out = {"nse": nse, "mb": y_hat.new_zeros(()), "rec": y_hat.new_zeros(())}
    loss = nse
    if penalties:
        out["mb"] = mass_balance_penalty(y_hat, batch["prcp_raw"], valid)
        out["rec"] = recession_penalty(y_hat, batch["prcp_raw"], batch["tmean_raw"],
                                       valid, q_std)
        out["rec_n_days"] = recession_qualifying_days(
            batch["prcp_raw"], batch["tmean_raw"], valid)
        loss = loss + lambda_mb * out["mb"] + lambda_rec * out["rec"]
    out["loss"] = loss
    return out


def nse_per_basin(y_hat: np.ndarray, y: np.ndarray, valid: np.ndarray,
                  basin_idx: np.ndarray, n_basins: int) -> np.ndarray:
    """Per-basin NSE (the metric, not the loss). NaN where a basin has no valid days."""
    out = np.full(n_basins, np.nan, dtype=np.float64)
    for b in range(n_basins):
        sel = basin_idx == b
        if not sel.any():
            continue
        v = valid[sel]
        if not v.any():
            continue
        yt = y[sel][v].astype(np.float64)
        yp = y_hat[sel][v].astype(np.float64)
        denom = ((yt - yt.mean()) ** 2).sum()
        if denom <= 0:
            continue
        out[b] = 1.0 - ((yp - yt) ** 2).sum() / denom
    return out
