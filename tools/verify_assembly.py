#!/usr/bin/env python3
# Copyright (c) 2026 Tewodros Syum Gebre
# SPDX-License-Identifier: MIT
"""G-M7 assembly verifier — Phase 1 manuscript.

Run by orchestrator_manuscript.py's audit every round and again at final
approval. Exits nonzero when artifacts that are supposed to mirror each other
have drifted.

    python3 tools/verify_assembly.py            # verify
    python3 tools/verify_assembly.py --freeze "6 Results"
                                                # record a section as frozen
    python3 tools/verify_assembly.py --rebuild-state
                                                # re-seed the build state

**What this proves, and what it cannot.** It records the source hashes of the
last known-good build in `qa/build_state.json` and fails loudly the moment
`manuscript.md` moves away from them. After a prose rewrite the typeset build is
stale by construction, and the honest report is "stale", not "pass".

The paper CAN be rebuilt here, contrary to what this file used to say: pandoc
ships inside `project/.venv` via pypandoc and `tectonic` is on PATH. So closing
this failure is a rebuild followed by `--rebuild-state`, not an Architect ruling
carrying an open item into the handoff.

Built PDFs are compared by extracted text, not by bytes: xdvipdfmx stamps a
/CreationDate into every compile, so a byte hash reports "changed outside the
build" after every legitimate rebuild. A stale
build that nobody declared is how a paper gets submitted with a PDF that
disagrees with its source.

**Frozen sections.** `qa/frozen_sections.json` maps a top-level heading to the
sha256 of its slice of `manuscript.md` at the moment the Architect froze it. A
frozen section whose hash moved is a post-freeze edit: legitimate only as a
ruled revision pass, never as a quiet fix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "manuscript.md"
SUPPLEMENT = ROOT / "supplementary.md"
BUILD_STATE = ROOT / "qa" / "build_state.json"
FROZEN = ROOT / "qa" / "frozen_sections.json"
BUILT = {"paper/main.tex": ROOT / "paper" / "main.tex",
         "paper/main.pdf": ROOT / "paper" / "main.pdf",
         "paper/supplementary.pdf": ROOT / "paper" / "supplementary.pdf"}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha(path: Path) -> str:
    """Hash what a file SAYS, not the bytes it happens to occupy.

    A PDF from tectonic/xdvipdfmx embeds a /CreationDate, so recompiling the
    same .tex yields different bytes every time. Hashing those bytes made
    "paper/main.pdf changed outside the build" fire after every single
    rebuild -- a false alarm this project chased repeatedly, looking for an
    editor that was never there. The extracted text is stable across
    recompiles and is what the guard actually cares about: whether the PDF
    still says what the build produced.
    """
    if path.suffix.lower() != ".pdf":
        return sha(path)
    out = subprocess.run(["pdftotext", str(path), "-"],
                         capture_output=True)
    if out.returncode != 0:                       # no pdftotext: fall back
        return sha(path)
    return hashlib.sha256(out.stdout).hexdigest()


def sections(text: str) -> dict[str, str]:
    """Top-level sections of the manuscript, heading -> body.

    Splits on `# ` headings only. The slice includes everything up to the next
    top-level heading, so a subsection edit moves its parent's hash — which is
    the point: freezing "6 Results" freezes what it contains.
    """
    parts = re.split(r"^# (.+)$", text, flags=re.MULTILINE)
    out = {}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].strip()] = parts[i + 1]
    return out


def check() -> list[str]:
    problems: list[str] = []
    for path in (MANUSCRIPT, SUPPLEMENT):
        if not path.is_file():
            problems.append(f"missing source of record: {path.name}")
    if problems:
        return problems

    if not BUILD_STATE.is_file():
        return [f"no build state at {BUILD_STATE.relative_to(ROOT)} — seed it "
                "with --rebuild-state so drift becomes detectable"]
    state = json.loads(BUILD_STATE.read_text())
    for name, path in (("manuscript.md", MANUSCRIPT),
                       ("supplementary.md", SUPPLEMENT)):
        recorded = state.get("sources", {}).get(name)
        if recorded and recorded != sha(path):
            problems.append(
                f"TYPESET BUILD STALE: {name} has changed since paper/ was "
                f"built ({recorded[:12]} -> {sha(path)[:12]}). paper/main.pdf "
                "no longer reflects the source. Rebuild it: pandoc ships "
                "inside project/.venv (pypandoc) and tectonic is on PATH --\n"
                "  PD=$(.venv/bin/python -c \"import pypandoc,os;"
                "print(os.path.dirname(pypandoc.get_pandoc_path()))\")\n"
                "  PATH=\"$PD:$PATH\" .venv/bin/python paper/build.py --tex "
                "&& (cd paper && tectonic main.tex)\n"
                "then re-seed with --rebuild-state.")
    for name, path in BUILT.items():
        recorded = state.get("built", {}).get(name)
        if path.is_file() and recorded and recorded != content_sha(path):
            problems.append(f"{name} changed outside the build "
                            f"({recorded[:12]} -> {content_sha(path)[:12]}); it is "
                            "generated, not edited")

    if FROZEN.is_file():
        frozen = json.loads(FROZEN.read_text())
        current = sections(MANUSCRIPT.read_text())
        for heading, recorded in frozen.get("sections", {}).items():
            if heading not in current:
                problems.append(f"frozen section vanished: {heading!r}")
            elif hashlib.sha256(
                    current[heading].encode()).hexdigest() != recorded:
                problems.append(
                    f"FROZEN SECTION EDITED: {heading!r} changed after being "
                    "ruled PASS. A post-freeze edit is a formal revision pass "
                    "— full diff against the frozen baseline, battery re-run, "
                    "every changed number re-verified — or it is drift.")
    return problems


def freeze(heading: str) -> None:
    current = sections(MANUSCRIPT.read_text())
    if heading not in current:
        sys.exit(f"no top-level section {heading!r} in manuscript.md. "
                 f"Have: {', '.join(sorted(current))}")
    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(FROZEN.read_text()) if FROZEN.is_file() else {}
    data.setdefault("sections", {})[heading] = hashlib.sha256(
        current[heading].encode()).hexdigest()
    FROZEN.write_text(json.dumps(data, indent=2) + "\n")
    print(f"frozen: {heading}")


def rebuild_state() -> None:
    BUILD_STATE.parent.mkdir(parents=True, exist_ok=True)
    BUILD_STATE.write_text(json.dumps({
        "note": "Source hashes at the last known-good typeset build. Refresh "
                "ONLY by Architect ruling, and only alongside an open item "
                "recording that paper/ needs rebuilding elsewhere.",
        "sources": {"manuscript.md": sha(MANUSCRIPT),
                    "supplementary.md": sha(SUPPLEMENT)},
        # content_sha, matching check(): a raw byte hash of a PDF can never
        # be reproduced, because xdvipdfmx stamps a /CreationDate.
        "built": {name: content_sha(path) for name, path in BUILT.items()
                  if path.is_file()},
    }, indent=2) + "\n")
    print(f"build state written: {BUILD_STATE.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", metavar="HEADING")
    ap.add_argument("--rebuild-state", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        freeze(args.freeze)
        sys.exit(0)
    if args.rebuild_state:
        rebuild_state()
        sys.exit(0)
    found = check()
    for problem in found:
        print(f"FAIL  {problem}")
    if not found:
        print("assembly verifier: ok (sources match the recorded build state; "
              "no frozen section has moved)")
    sys.exit(1 if found else 0)
