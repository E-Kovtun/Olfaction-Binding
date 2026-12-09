#!/usr/bin/env python
"""One-time caches before any baseline / graph run.

Two genuinely repeated preprocessing steps are cached on disk:

* LORAX: SMILES tokenisation + per-residue protein padding.
* MolOR: `dgl.batch` of 128 molecule graphs per training batch (the 14-core
  CPU step), one file per HDBSCAN repeat.

ProSmith and Hladis use the shared NumPy protein pad in `orbind/batch_utils.py`;
their molecule graphs are built once per run in memory. OlfaGraph needs no
cache: its graph is rebuilt per split and trains in about a minute.

Usage:
    .venv-controls/bin/python scripts/rebuttal/precompute_caches.py
    .venv-controls/bin/python scripts/rebuttal/precompute_caches.py --force
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
LORAX_CACHE = ROOT / "data" / "processed" / "lorax_cache" / "m2or_chemberta_esm3"
LORAX_BUILD = ROOT / "scripts" / "rebuttal" / "build_lorax_cache.py"
LORAX_PY = ROOT / ".venv-controls" / "bin" / "python"

MOLOR_CACHE = ROOT / "data" / "processed" / "molor_cache" / "hdbscan"
MOLOR_BUILD = ROOT / "scripts" / "rebuttal" / "build_molor_cache.py"
MOLOR_PY = ROOT / ".venv-molor" / "bin" / "python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if present")
    args = ap.parse_args()

    if LORAX_CACHE.exists() and not args.force:
        print(f"cache present: {LORAX_CACHE}")
    else:
        print(f"building LORAX cache {LORAX_CACHE} ...")
        subprocess.run([str(LORAX_PY), str(LORAX_BUILD)], check=True)

    have_molor = (MOLOR_CACHE / "repeat_42.pt").exists()
    if have_molor and not args.force:
        print(f"cache present: {MOLOR_CACHE}")
    else:
        print(f"building MolOR cache {MOLOR_CACHE} ...")
        subprocess.run([str(MOLOR_PY), str(MOLOR_BUILD)], check=True)

    print("done: LORAX + MolOR caches ready. ProSmith/Hladis use the shared "
          "NumPy pad; OlfaGraph needs no cache.")


if __name__ == "__main__":
    main()
