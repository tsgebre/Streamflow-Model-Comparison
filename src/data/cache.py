# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""On-disk cache for the preprocessed pipeline (docs/design.md §i).

Stored as individual `.npy` files plus a JSON manifest rather than a single `.npz`,
because `np.savez` writes a ZIP archive that embeds file mtimes — which would make
the cache non-reproducible byte-for-byte. `np.save` output is deterministic, so
building twice yields identical checksums.

Layout under `cache/`:
    manifest.json      shapes, dtypes, feature names, split bounds, provenance
    dates.npy          (T,)      datetime64[D]
    dynamic.npy        (B, T, F) float32   raw units
    q.npy              (B, T)    float32   mm/day, NaN where unobserved
    q_gap.npy          (B, T)    bool      True where genuinely unobserved
    static.npy         (B, S)    float32   raw units
    windows_<split>.npy (N, 2)   int32     (basin_index, start_index)
    norm_*.npy                             train-split normalization statistics
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from .config import CACHE_DIR

MANIFEST = "manifest.json"


def _save(path, arr) -> None:
    with open(path, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)


def write(bundle: dict, cache_dir=CACHE_DIR) -> dict:
    """Persist a bundle. Returns the manifest that was written."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    arrays = {
        "dates": bundle["dates"],
        "dynamic": bundle["dynamic"],
        "q": bundle["q"],
        "q_gap": bundle["q_gap"],
        "static": bundle["static"],
    }
    for split, tbl in bundle["windows"].items():
        arrays[f"windows_{split}"] = tbl
    for k, v in bundle["norm"].items():
        arrays[f"norm_{k}"] = np.asarray(v)

    for name, arr in arrays.items():
        _save(cache_dir / f"{name}.npy", np.ascontiguousarray(arr))

    manifest = {
        "gauge_ids": list(bundle["gauge_ids"]),
        "hucs": list(bundle["hucs"]),
        "dynamic_features": list(bundle["dynamic_features"]),
        "static_features": list(bundle["static_features"]),
        "split_bounds": {k: [int(v[0]), int(v[1])]
                         for k, v in bundle["split_bounds"].items()},
        "seq_len": int(bundle["seq_len"]),
        "warmup_len": int(bundle["warmup_len"]),
        "arrays": {name: {"shape": list(np.shape(arr)), "dtype": str(np.asarray(arr).dtype)}
                   for name, arr in sorted(arrays.items())},
    }
    (cache_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def read(cache_dir=CACHE_DIR) -> dict:
    """Load a bundle written by `write`."""
    manifest = json.loads((cache_dir / MANIFEST).read_text())
    out: dict = {"manifest": manifest}
    for name in manifest["arrays"]:
        out[name] = np.load(cache_dir / f"{name}.npy", allow_pickle=False)

    out["windows"] = {k[len("windows_"):]: v for k, v in out.items()
                      if k.startswith("windows_")}
    out["norm"] = {k[len("norm_"):]: v for k, v in out.items() if k.startswith("norm_")}
    out["gauge_ids"] = manifest["gauge_ids"]
    out["hucs"] = manifest["hucs"]
    out["dynamic_features"] = manifest["dynamic_features"]
    out["static_features"] = manifest["static_features"]
    out["split_bounds"] = {k: tuple(v) for k, v in manifest["split_bounds"].items()}
    out["seq_len"] = manifest["seq_len"]
    out["warmup_len"] = manifest["warmup_len"]
    return out


def exists(cache_dir=CACHE_DIR) -> bool:
    return (cache_dir / MANIFEST).is_file()


def checksums(cache_dir=CACHE_DIR) -> dict[str, str]:
    """SHA-256 per cache file, for reproducibility checks."""
    out = {}
    for path in sorted(cache_dir.iterdir()):
        if path.is_file():
            out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def total_bytes(cache_dir=CACHE_DIR) -> int:
    return sum(p.stat().st_size for p in cache_dir.iterdir() if p.is_file())
