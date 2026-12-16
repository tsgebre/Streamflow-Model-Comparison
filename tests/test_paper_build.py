# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""Regression test for the F-3 defect (R1-006/D-2): paper/build.py's
md_table_to_latex split every '|' as a column separator regardless of
escaping, so a cell containing a literal `\\|g1\\|` (absolute-value bars)
split a 2-column row into 4. Fixed to split on UNESCAPED pipes only, then
unescape `\\|` -> `|` per cell.

This test is written against the ACTUAL corrupting row from manuscript.md
§6.2 (the A14 block-mean-skewness row), not a synthetic stand-in, so it
regresses on the real defect rather than a look-alike.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))

import build as paper_build  # noqa: E402

# Verbatim from manuscript.md lines 730-739 (§6.2 primary-contrast table),
# the block that contains the corrupting cell.
REAL_TABLE_BLOCK = """\
| Quantity | Value |
|---|---|
| Hodges\u2013Lehmann \u0394NSE | **\u22120.224394** |
| Across-basin median (descriptive companion) | \u22120.178723 |
| *T* (mean of 18 HUC-02 block means) | \u22120.366038 |
| Exact two-sided sign-flip *p* (2\u00b9\u2078 enumeration) | 0.000511169 (symmetry-sensitive; see below) |
| Block-mean skewness *g*\u2081 | \u22122.9149 \u2014 **A14 trigger FIRED** (\\|*g*\u2081\\| > 1.0) |
| Block-level sign test *p* (**operative inference**) | **0.0308838** |
"""


def _n_data_columns(latex: str) -> int:
    """Count columns from the header row (first '\\\\'-terminated line after
    the top rule): (number of '&') + 1. The emitter wrote booktabs \\toprule
    for the IEEE build and writes the Copernicus class's \\tophline since the
    HESS migration; the test is about column structure, not the rule macro,
    so it accepts either."""
    m = re.search(r"\\(?:toprule|tophline)\n(.*?)\\\\", latex, re.S)
    assert m, "no header row found in generated LaTeX"
    header = m.group(1)
    return header.count("&") + 1


def test_fixed_md_table_to_latex_keeps_escaped_pipe_row_as_two_columns():
    """The defect's exact failure mode: a 2-column table whose one cell
    contains `\\|g1\\|` must render as 2 columns, not 4."""
    latex = paper_build.md_table_to_latex(REAL_TABLE_BLOCK, 0)
    assert _n_data_columns(latex) == 2, (
        "table split into the wrong number of columns -- the F-3 defect "
        "has regressed:\n" + latex)


def test_fixed_md_table_to_latex_unescapes_pipe_in_cell_content():
    """The absolute-value bars must survive as literal '|' characters in
    the emitted cell text, not vanish or become column breaks."""
    latex = paper_build.md_table_to_latex(REAL_TABLE_BLOCK, 0)
    # find the skewness data row (last row before bottomrule that mentions
    # "A14 trigger")
    row = next(l for l in latex.splitlines() if "A14 trigger" in l)
    assert row.count("&") == 1, ("skewness row split into extra columns:\n"
                                 + row)
    # exactly one '&' means the pipes inside the cell did NOT become column
    # separators; the unescaped '|' characters must be present in the cell
    assert "|" in row.split("&", 1)[1], (
        "escaped pipes were not restored to literal '|' in the cell text:\n"
        + row)


def test_fixed_md_table_to_latex_other_tables_unaffected():
    """A plain table with no escaped pipes anywhere must be completely
    unaffected by the fix (same column count, same cell text) -- the split
    regex change must be a no-op when there is nothing to unescape."""
    plain = "| System | Median |\n|---|---|\n| `lstm_f` | 0.6831 |\n"
    latex = paper_build.md_table_to_latex(plain, 0)
    assert _n_data_columns(latex) == 2
    row = next(l for l in latex.splitlines() if "0.6831" in l)
    assert row.count("&") == 1


def test_split_regex_does_not_split_on_escaped_pipe_but_does_on_bare_pipe():
    """Direct unit check on the split primitive used inside the fix."""
    parts = re.split(r"(?<!\\)\|", r"a | b \| c | d")
    assert parts == ["a ", " b \\| c ", " d"]
