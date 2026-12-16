# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Data pipeline for the AR-masking streamflow study (docs/design.md §b, §c, §e, §i).

No model or training code lives here.
"""

from . import cache, config, loading, masking, normalize, pet, pipeline, splits

__all__ = ["cache", "config", "loading", "masking", "normalize", "pet", "pipeline",
           "splits"]
