# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Normalization statistics — computed on the train split ONLY (docs/design.md §b).

The statistics are a function of train-split days alone. `fit` takes the split bounds
and slices accordingly, so passing arrays that also contain validation and test data
cannot change the result — the property `tests/test_pipeline.py` asserts by recomputing
with val+test physically removed.

Missing discharge (NaN) is excluded from the target statistics; it is never treated as
zero flow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Normalizer:
    dynamic_mean: np.ndarray  # (F,)
    dynamic_std: np.ndarray   # (F,)
    static_mean: np.ndarray   # (S,)
    static_std: np.ndarray    # (S,)
    q_mean: float
    q_std: float

    def transform_dynamic(self, x: np.ndarray) -> np.ndarray:
        return (x - self.dynamic_mean) / self.dynamic_std

    def transform_static(self, x: np.ndarray) -> np.ndarray:
        return (x - self.static_mean) / self.static_std

    def transform_q(self, q: np.ndarray) -> np.ndarray:
        return (q - self.q_mean) / self.q_std

    def inverse_q(self, z: np.ndarray) -> np.ndarray:
        return z * self.q_std + self.q_mean

    def as_dict(self) -> dict:
        return {
            "dynamic_mean": self.dynamic_mean, "dynamic_std": self.dynamic_std,
            "static_mean": self.static_mean, "static_std": self.static_std,
            "q_mean": np.asarray([self.q_mean], dtype=np.float64),
            "q_std": np.asarray([self.q_std], dtype=np.float64),
        }

    @staticmethod
    def from_dict(d: dict) -> "Normalizer":
        return Normalizer(
            dynamic_mean=d["dynamic_mean"], dynamic_std=d["dynamic_std"],
            static_mean=d["static_mean"], static_std=d["static_std"],
            q_mean=float(np.asarray(d["q_mean"]).ravel()[0]),
            q_std=float(np.asarray(d["q_std"]).ravel()[0]),
        )


_EPS = 1e-8


def _check_variance(std, names, kind: str) -> None:
    """Refuse to normalize a feature that carries no train-split variance.

    Flooring with an epsilon would silently keep a dead channel and, worse, turn any
    later nonzero value into an enormous normalized magnitude. See config.MIN_FEATURE_SD.
    """
    from .config import MIN_FEATURE_SD

    bad = [(names[i] if names and i < len(names) else str(i), float(std[i]))
           for i in np.where(np.asarray(std) < MIN_FEATURE_SD)[0]]
    if bad:
        detail = ", ".join(f"{n} (SD={v:.3g})" for n, v in bad)
        raise ValueError(
            f"{kind} feature(s) with train-split SD < {MIN_FEATURE_SD:g}: {detail}. "
            "A constant feature carries no information and cannot be standardized; "
            "drop it rather than flooring its SD.")


def fit(dynamic: np.ndarray, q: np.ndarray, static: np.ndarray,
        train_lo: int, train_hi: int,
        dynamic_names=None, static_names=None) -> Normalizer:
    """Fit on train-split days only.

    dynamic (B, T, F), q (B, T), static (B, S); train_lo/train_hi are inclusive
    day indices bounding the train split.
    """
    d = dynamic[:, train_lo:train_hi + 1, :].reshape(-1, dynamic.shape[-1]).astype(np.float64)
    qq = q[:, train_lo:train_hi + 1].reshape(-1).astype(np.float64)
    qq = qq[np.isfinite(qq)]

    dyn_mean = d.mean(axis=0)
    dyn_std = d.std(axis=0)
    st = static.astype(np.float64)
    st_mean = st.mean(axis=0)
    st_std = st.std(axis=0)

    _check_variance(dyn_std, dynamic_names, "dynamic")
    _check_variance(st_std, static_names, "static")
    _check_variance([qq.std()], ["q"], "target")

    return Normalizer(
        dynamic_mean=dyn_mean, dynamic_std=dyn_std,
        static_mean=st_mean, static_std=st_std,
        q_mean=float(qq.mean()), q_std=float(qq.std()),
    )
