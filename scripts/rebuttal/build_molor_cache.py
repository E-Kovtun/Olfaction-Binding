"""Prebuild MolOR's DGL batches for each HDBSCAN split.

The old loader called `dgl.batch` and padded proteins on every epoch; the
batches are deterministic given the split, so pay for them once. Batch
composition is fixed; the loader only shuffles the prebuilt batches.
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from orbind import regimes  # noqa: E402
from orbind.molor_extractor import MolorExtractor, build_molor_batches  # noqa: E402
from orbind.prosmith_extractor import _M2ORWeights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "molor_cache" / "hdbscan"))
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

    pairs = regimes.full_full_pairs()
    ext = MolorExtractor(
        name="cls",
        protein_path=str(ROOT / "data/embeddings/proteins/esm3_per_residue_m2or.npz"),
        task="classification",
    )
    ext._ensure_loaded()
    ext._ensure_graphs(pairs)
    w = _M2ORWeights.maybe_build(pairs)

    for seed in args.repeats:
        tr, va, te = regimes.load_split("cluster_hdbscan", seed)
        tr_df, va_df, te_df = pairs.iloc[tr], pairs.iloc[va], pairs.iloc[te]
        wtr = None if w is None else w.per_row[tr]
        wva = None if w is None else w.per_row[va]
        wte = None if w is None else w.per_row[te]
        print(f"repeat {seed}: building ...", flush=True)
        cache = dict(
            train_idx=np.asarray(tr),
            train=build_molor_batches(tr_df, ext._graphs, ext._proteins, wtr,
                                      ext._max_node_len, ext.batch_size),
            val=build_molor_batches(va_df, ext._graphs, ext._proteins, wva,
                                    ext._max_node_len, ext.batch_size),
            test=build_molor_batches(te_df, ext._graphs, ext._proteins, wte,
                                     ext._max_node_len, ext.batch_size),
        )
        p = out / f"repeat_{seed}.pt"
        torch.save(cache, p)
        print(f"repeat {seed}: {len(cache['train'])} train batches -> {p} "
              f"({p.stat().st_size / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
