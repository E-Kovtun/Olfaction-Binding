# Rebuttal experiments — E7 cluster split (Cell A)

Everything for the reviewer's Q4b lives here. The split builder is next to the
other split scripts (`scripts/preprocessing/05_build_cluster_splits.py`); this
folder holds the Cell A runners and the reader.

## What was built

`cluster_cold_70`: 5 cold-molecule splits (seeds 42–46) of M2OR, built with

* ECFP4 (Morgan2, 2048) fingerprints of all 596 pool odorants;
* Butina sphere-exclusion clusters at similarity τ=0.70;
* a greedy whole-cluster assignment that admits a cluster to test/val only if its
  **maximum** similarity to every cluster currently in train is < 0.70. This is
  stricter than plain Butina and guarantees `max Tanimoto(test, train) < 0.70`.

Each split: test ≈64 odorants / 786 rows / 270 positives (prevalence ≈0.34),
val ≈32, train ≈500. 15 keys were written into
`data/processed/full_full_split_indices.npz` (`cluster_cold_70_{seed}_{train,val,test}`);
the pre-existing file is backed up as `full_full_split_indices.npz.bak_2026-11-11`.
Diagnostics: `results/rebuttal/cluster_splits/diagnostics.csv`.

Why τ=0.70 and not 0.60: at τ=0.60 the hard-cold set is only 60 molecules, gives
`val=0`, and is identical across seeds (the 0.60 similarity graph is one giant
component). τ=0.70 is the smallest threshold that supports five independent,
balanced splits. See `_analysis/notes/` for the full diagnostic table.

## Runs

```bash
# Cell A: graph + XGBoost-base on the five splits (GPU 0, heads on CPU)
bash scripts/rebuttal/run_cellA_cluster70.sh
# profile baselines: response_only and response_only+ESM
bash scripts/rebuttal/run_profile_cluster70.sh
# reader
python scripts/rebuttal/e7_table.py
```

Outputs: `results/rebuttal/graph/cluster70/`, `results/rebuttal/profile/`,
`results/rebuttal/tables/`.

The sweep runs with `ORBIND_BOOST_DEVICE=cpu`, so the graph trainings share GPU 0
and the XGBoost heads stay off it — several concurrent XGBoost processes on one
card abort in `cuMemUnmap` (`orbind/docs/gotchas.md`). `--per-gpu 4` is the tested
setting; `--per-gpu 1` is the fallback.

Do not touch the v13 renders or the v5 `inductive_molecule_v5` keys; the paper's
Table 1 lives on `results/graph/v14_esm3_paper` + `results/ensemble_logs_esm3`.
