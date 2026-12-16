# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
