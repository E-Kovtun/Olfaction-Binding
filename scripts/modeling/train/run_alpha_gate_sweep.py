#!/usr/bin/env python
"""v8: sweep the alpha gate on Carey / Hallem-Carlson, both primary regimes.

WHAT THE GATE IS. The receptor vector the boost eventually reads is

    z_prot = (1 - alpha) * frozen_SVD(ESM)  +  alpha * signed_graph(...)

with both branches RMS-normalised, the structural branch fit on TRAIN receptors and
frozen, and alpha fixed before training and used unchanged at inference. See
`orbind.gnn_extractor.GnnSignedExtractor.alpha`.

WHY IT EXISTS. In the historical graph the only path from ESM to the receptor
embedding is trainable, and 900 epochs of binding loss empty it: measured on the
(k, phi) grid, the refined receptor cloud sits AT the permutation null against ESM
(z = +0.4 on CC) while scoring z = +11 against the response profile, in every cell of
a two-axis ablation. Both of those axes removed information; neither could pull back
toward structure, because nothing in the architecture ever pulled that way. The
structural end was reachable only by not training. A frozen branch is a path the
optimizer cannot drain, which is what turns "structure vs function" from a pair of
ablations into one dial with two known ends:

    alpha = 0   the receptor cloud IS ESM's geometry -- exactly, on the train span,
                since the branch is an isometry there (uncentered, so cosines and
                not merely distances are preserved)
    alpha = 1   the historical graph, up to one global scalar no geometry sees

WHAT IS MEASURED. Every cell reports both halves at once:

  PREDICTION  the pipeline's own head -- `train_boost` on [ z_prot || raw molecule ],
              the `cls+mol` combo, and on [ z_prot || raw ESM || molecule ], the
              `cls+prot+mol` one -- both fitted on the SAME trained graph, see TWO
              HEADS below. R2/RMSE/MAE/Pearson/Spearman on the fold's test rows. Alongside it two references that are not the graph at all:
              `boost_full` = [ raw ESM || molecule ] (what the graph must beat) and
              `naive` = the constant train mean (R2's honest zero).
  GEOMETRY    the three second-order readouts (RSA, CCA, Procrustes) of the receptor
              cloud against raw ESM and against the TRAIN response profile, each with
              its own permutation null, so the dial can be watched moving. Train
              columns only -- the diagnostic must not see test odorants.

`graph_legacy` (alpha=None, the pre-v8 model) is OPT-IN (`--legacy`), and the reason
it stopped being automatic is `--seed-graph`. Legacy and the dial's alpha=1 end are the
same computation on the same input -- rho=1 short-circuits to the embedding dict, the
gate is off in both, `onehot_nodes` is off in both -- so their gap only ever measured the
initialisation lottery. Seed the graph and that lottery is gone: legacy becomes a
bit-for-bit rerun of a cell the sweep already has, at a sixth of the graph budget.

It is still worth running where it still says something:
  * the HEADLINE TABLE, where "legacy GNN" is a row of its own (`--no-gate --legacy`);
  * once per new series as a smoke test that rho=1 really is the identity it claims
    (`alpha_grid.anchor_check` compares exactly those two arms);
  * any UNSEEDED series, where the pair is a free measurement of run-to-run noise.

DATASETS. cc/hc are the complete continuous insect panels: regression, R2/RMSE/MAE/
Pearson/Spearman, upstream's `rand` and our stratified `our_inductive` folds. m2or is
the sparse binary pool: classification, AUROC/AUPRC/MCC/F1, LORaX folds 1-5 for
transductive and cold-molecule seeds 42-46 for `inductive_molecule_v5`. The MP-edge
variant defaults per dataset -- q99/greedy on m2or, where coverage is heavy-tailed and
the quantile picks a hub core, q0/coverage on the insects, whose complete matrix leaves
the quantile nothing to cut -- and on m2or it is part of the filename, so both coexist.

REPEATS ARE FOLDS x SEEDS. A fold changes WHICH ROWS are held out; a seed changes the
model's own draw -- graph init, the bag, and the head's subsample/colsample. Five folds
at one seed bound the first and say nothing about the second, and the second was
measured at +/-0.007 (graph, GPU scatter) to ~0.02 (head lottery), which is the size of
the effects being claimed. So an error bar meant for print needs both axes. Seed 42 is
the ensembler's own default and the seed every reported number stands on; extra seeds
extend that row rather than replacing it.

    # the headline table: no gate, both node kinds, 5 seeds x 5 folds
    python scripts/modeling/train/run_alpha_gate_sweep.py --dataset cc hc m2or \\
        --mol-source chemberta --seeds 42 43 44 45 46 --no-gate --legacy \\
        --max-parallel 4 --gpus 0 1 2 3
    # the dial: one seed, dense alpha, one-hot nodes (where alpha is honest)
    python scripts/modeling/train/run_alpha_gate_sweep.py --dataset cc hc m2or \\
        --mol-source chemberta --nodes onehot \\
        --alphas 0 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0

WHAT ONE RUN WRITES -- three files, one computation:

    metrics_*.csv       the TEST rows, in the schema every existing reader parses.
    val_metrics_*.csv   the same fitted head scored on VALIDATION. This is the only
                        split alpha may be CHOSEN on: alpha is a hyperparameter, fixed
                        before training and used unchanged at inference, so picking it
                        by the score on the folds the paper reports is selection on the
                        test set. See scripts/analysis/alpha_choice.py --select-on val.
    records_*.csv       EVERY row -- train, val and test -- with per-cell wall clock
                        (graph and head separately), split sizes, the geometry readouts,
                        and provenance (git commit, host, run start). The full dump; the
                        other two are views of it, so they cannot disagree.

Scoring all three splits costs two extra predicts per cell and no extra training: the
head is fit ONCE and asked three times. Refitting per split would make each column a
different model and the val number would stop being about the reported one.

TWO HEADS ON ONE GRAPH (`--combos`, both by default). Training the graph is the cost of
a cell; a boosting head is seconds. So every head asked for is fitted on the SAME
receptor cloud, and each is its own set of rows, told apart by the `combo` column:

    cls+mol        [ z_prot || molecule ]              the graph REPLACES ESM
    cls+prot+mol   [ z_prot || raw ESM || molecule ]   the graph ADDS to what boost reads

One graph under both is also what makes their difference readable: with two trainings
it would carry the graph's own draw on top of the ESM block.

A directory that already holds some heads is BACKFILLED, not recomputed. A cell whose
`cls+mol` rows are on disk and whose `cls+prot+mol` rows are not gets a job for the
missing head only, and that job
  1. rebuilds the receptor cloud from the cell's dump and refits the head that IS
     recorded; if that reproduces the recorded test metric to 1e-4, the dump is the
     cloud those rows came from, and the new head is fitted on it with no graph
     trained -- `z_source=dump`, geometry inherited from the recorded row;
  2. otherwise (no dump, no z_prot in it, a receptor missing, no reproduction, or
     `--no-reuse-dumps`) trains the graph again and fits only the missing head --
     `z_source=retrained`. With --seed-graph that is the same model up to CUDA scatter
     order; on an unseeded series it is a different draw, and the column says so.
The dump is only ever ADDED to: a backfill never replaces the cloud or the predictions
the rows already on disk were computed from.

Rows written before the column existed read as `cls+mol`, the only head there was, and
every reader keeps to ONE head -- `alpha_grid.load(combo=...)`, `--graph-combo` on the
table scripts, default `cls+mol`. A frame holding both would average two models into
one number.

SEEDING THE GRAPH (`--seed-graph`). Off by default, and the default is the historical
behaviour: `_train_one` never applied `hp["seed"]`, so the graph's weights came from
torch's global RNG -- drawn from OS entropy at first use, then advanced by whatever else
that worker process trained first. That is why the `gate alpha=1` and `graph_legacy`
arms, which are provably the same computation on the same input (rho=1 returns the
embedding file unchanged; legacy switches the dial off), do not land on the same number:
their gap is a free measurement of the init lottery, pooled at 0.006 on both metric
scales. With the flag the lottery is gone -- though not bit-determinism, since the
message passing's scatter-add on CUDA is atomic and reorders between runs.

It is opt-in because turning it on changes every number already in results/graph/. A run
with it is a NEW series, not more folds of an old one, and every row carries a
`seeded_graph` column saying which kind it is.

Resumable: a finished (arm, alpha, fold, seed) is skipped -- the test row is written
last, so a cell killed mid-way is recomputed rather than left with train and val only.
The parent process is the sole writer of all three files. A records file written before
seeds existed is read as seed 42, so an old series is extended, not recomputed. A
directory holding a metrics file but NO records file is refused: it predates the dump,
and resuming into it would produce a records file covering only the cells that happened
to be missing. Point --out somewhere new, --force to recompute in place, or run
scripts/analysis/val_rescore.py to add val to the old run without retraining.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

_root = pathlib.Path(__file__).resolve()
while not (_root / "pyproject.toml").exists():
    _root = _root.parent
sys.path.insert(0, str(_root))

from orbind.baselines import fit_boost, predict_scores            # noqa: E402
from orbind.dataset import (                                       # noqa: E402
    METRICS as METRIC_FNS, METRICS_FULL, load_npz_dict)
from orbind.gnn_extractor import GnnSignedExtractor                # noqa: E402
from orbind.regimes import full_full_pairs, load_split           # noqa: E402
from orbind.regimes_ofm import DATASETS as OFM_DATASETS            # noqa: E402
from orbind.regimes_ofm import ofm_indices, ofm_pairs              # noqa: E402
from orbind.gpu_dashboard import (                                 # noqa: E402
    Dashboard, plan_placement, visible_gpus)
from scripts.modeling.analysis.mechanism_holdout import (          # noqa: E402
    GEOMETRY, geometry_nulls)

# What each regime name means per dataset. On the insects `rand` is i.i.d. and
# `our_inductive` is the stratified cold-molecule family -- upstream's `scaf` is
# cold-molecule too but its fold 1 is degenerate (test sd 0.215), so a sweep must not
# be read off it. On M2OR they are the LORaX folds and the v5 cold-molecule split, the
# two the paper's tables use. The ligand-class holdout ("special-inductive") is a
# different script: scripts/modeling/analysis/mechanism_holdout.py
FAMILY = {"cc": {"transductive": "rand", "inductive": "our_inductive"},
          "hc": {"transductive": "rand", "inductive": "our_inductive"},
          "cc_shrinked": {"transductive": "rand", "inductive": "our_inductive"},
          "hc_shrinked": {"transductive": "rand", "inductive": "our_inductive"},
          "cc_shrinked50": {"transductive": "rand", "inductive": "our_inductive"},
          "hc_shrinked50": {"transductive": "rand", "inductive": "our_inductive"},
          "m2or": {"transductive": "transductive",
                   "inductive": "inductive_molecule_v5",
                   "cluster70": "cluster_cold_70",
                   "butina60": "cluster_butina_60",
                   "hdbscan": "cluster_hdbscan"}}
# M2OR's repeats are cold-molecule SEEDS, not folds, for the inductive regime.
REPEATS = {"cc": {}, "hc": {}, "cc_shrinked": {}, "hc_shrinked": {},
           "cc_shrinked50": {}, "hc_shrinked50": {},
           "m2or": {"transductive": [1, 2, 3, 4, 5],
                    "inductive": [42, 43, 44, 45, 46],
                    "cluster70": [42, 43, 44, 45, 46],
                    "butina60": [42, 43, 44, 45, 46],
                    "hdbscan": [42, 43, 44, 45, 46]}}
TASK = {"cc": "regression", "hc": "regression", "m2or": "classification",
        "cc_shrinked": "regression", "hc_shrinked": "regression",
        "cc_shrinked50": "regression", "hc_shrinked50": "regression"}
TASK_METRICS = {"regression": ["R2", "RMSE", "MAE", "Pearson", "Spearman"],
                "classification": ["AUROC", "AUPRC", "MCC", "F1"]}
# The MP-edge variants. On M2OR coverage is heavy-tailed and q99+greedy picks a hub
# core -- that is the graph every M2OR number in the paper stands on. On the complete
# insect matrices the quantile has nothing to cut, so q0/coverage is theirs.
VARIANTS = {"q99greedy": dict(q=0.99, criterion="greedy_pair_cover",
                              k_mode="coverage_quantile"),
            "q0cov": dict(q=0.0, criterion="coverage", k_mode="coverage_quantile")}
# A shrunk panel keeps its PARENT's variant, not M2OR's. The mask is the one thing that
# differs from the complete run; switching the edge variant at the same time would
# confound "sparsity did it" with "hub selection did it".
DEFAULT_VARIANT = {"cc": "q0cov", "hc": "q0cov", "m2or": "q99greedy",
                   "cc_shrinked": "q0cov", "hc_shrinked": "q0cov",
                   "cc_shrinked50": "q0cov", "hc_shrinked50": "q0cov"}
GEOMS = ["rsa", "cca", "procrustes"]
REFS = ["esm", "fun"]
# The molecule source is BOTH the boost's molecular half and the graph's molecule node
# features, so switching it moves every arm at once -- which is the point: the paper
# reports GNN-vs-boost on more than one source. ChemBERTa is the primary one; GIN stays
# because the earlier series was run on it. Only `gin` is untagged in the filename, and
# only because the files already on disk were written before this flag existed; every
# row also carries a `mol_source` column, so nothing has to be inferred from a name.
MOL_SOURCES = {"chemberta": {None: "data/embeddings/molecules/chemberta_77m_{ds}.npz"},
               "gin": {None: "data/embeddings/molecules/gin_supervised_contextpred_{ds}.npz",
                       "m2or": "data/embeddings/molecules/"
                               "gin_supervised_contextpred_all_m2or.npz"},
               # ECFP4, 2048 binary bits from `embed_molecules_ecfp.py`. It is the
               # third source the paper reports GNN-vs-boost on, and the only one
               # that is not learned -- so a conclusion that holds here does not
               # depend on any pretrained molecular model. No per-dataset special
               # case: one file per dataset, all written by the same script.
               "ecfp": {None: "data/embeddings/molecules/ecfp_{ds}.npz"}}
# The receptor embedding of record, ESM3, one file per dataset. Until 26.09.2026 the
# default was ESM-1b ({None: "esm1b_650m_mean_{ds}.npz", "m2or": "esm1b_650m_mean.npz"});
# a root built on it (results/graph/v9_seeded) is topped up only with an explicit
# --prot-embeddings pointing back at those files.
PROT_SOURCE = {None: "data/embeddings/proteins/esm3_{ds}.npz"}
UNTAGGED_MOL = "gin"
# Which panel's EMBEDDING FILES a dataset reads. A shrunk panel changed only which cells
# count as measured -- its receptors and odorants are its parent's, so it shares every
# npz with it and none has to be regenerated. Keyed here rather than by adding an entry
# per molecule source, so `gin` and `ecfp` follow without a second edit.
# Derived, not typed: `base` already says which panel a shrunk tag was cut from, and a
# second hand-kept copy of that fact is exactly how a new tag ends up resolving its
# embeddings against a file named after itself, which does not exist.
EMBEDDING_BASE = {k: v["base"] for k, v in OFM_DATASETS.items() if "base" in v}


# Which held-out set a row is scored on. `train` is in the dump because an overfit
# head is invisible in a test column and obvious next to a train one; it costs one
# predict. `val` is what alpha may be CHOSEN on -- see scripts/analysis/alpha_choice.py.
SPLITS = ["train", "val", "test"]
# (labels, receptor ids, molecule ids) per split, as `_fold_prep` names them.
SPLIT_KEYS = {"train": ("y_tr", "rec_tr", "mol_tr"),
              "val": ("y_va", "rec_va", "mol_va"),
              "test": ("y_te", "rec_te", "mol_te")}
SPLIT_SHORT = {"train": "tr", "val": "va", "test": "te"}

# THE HEADS FITTED ON ONE GRAPH, in canonical order. See TWO HEADS in the docstring.
GRAPH_COMBOS = ("cls+mol", "cls+prot+mol")
# The reference arms have exactly one construction each; recorded so a row describes
# itself, and so the resume key has the same shape for every arm.
REF_COMBO = {"boost_full": "prot+mol", "naive": "const"}
# What a graph row written before the column existed IS: the sweep fitted nothing else.
LEGACY_COMBO = "cls+mol"
# Where each head's per-pair test predictions go in the cell's npz. `pred` keeps its old
# meaning, so every reader of a dump already on disk still gets what it expects.
PRED_KEY = {"cls+mol": "pred", "cls+prot+mol": "pred_prot"}
# The same two heads on the VALIDATION rows. Separate keys, so a reader of a dump written
# before this existed sees exactly what it saw before. They are here for one reason: MCC
# and F1 are scored at a fixed 0.5 cut, and choosing that cut on validation instead --
# the ordinary thing to do on an imbalanced pool -- cannot be done from an aggregate.
VAL_PRED_KEY = {"cls+mol": "pred_va", "cls+prot+mol": "pred_va_prot"}
OF_RECORD = {"regression": "R2", "classification": "AUROC"}
# How close a head refitted on a DUMPED cloud must land to the number recorded when the
# graph was trained. XGBoost on the same float32 inputs with the same seed repeats
# itself (val_rescore measured ~1e-6); past this the dump is not the cloud those rows
# came from, and the backfill retrains instead of trusting it.
DUMP_TOL = 1e-4


def combos_wanted(args):
    """The heads this run fits, in canonical order whatever order the flag listed."""
    asked = getattr(args, "combos", None) or GRAPH_COMBOS
    return tuple(c for c in GRAPH_COMBOS if c in asked)


def _is_cell_col(name):
    """Columns that belong to the CELL -- the trained graph -- and not to a head: the
    geometry of the receptor cloud and the gate's anchor rank. A head backfilled from a
    dump inherits them from the row it is added beside."""
    return name == "k_pca" or any(name in (f"{g}_{r}", f"{g}_{r}_z")
                                  for g in GEOMS for r in REFS)


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_root,
                              capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip()
    except Exception:                       # noqa: BLE001 -- provenance is not the job
        return ""


_PROV = None


def provenance(args):
    """Stamped on every record row. A dump that cannot say which code and which
    embedding files produced it is a table of numbers, not evidence -- and six months
    from now the difference matters more than the numbers do."""
    global _PROV
    if _PROV is None:
        _PROV = dict(commit=_git_commit(), host=socket.gethostname(),
                     started=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dict(_PROV)


def splits_wanted(args, P):
    """The splits to score. An empty val is normal on some split families and must not
    become a row of NaN that later reads as a failure."""
    out = ["test"]
    if len(P["va"]):
        out.insert(0, "val")
    if getattr(args, "score_train", True):
        out.insert(0, "train")
    return out


def paths(ds, args):
    emb = EMBEDDING_BASE.get(ds, ds)
    src = MOL_SOURCES[args.mol_source]
    mp = args.mol_embeddings or src.get(emb, src[None])
    pp = args.prot_embeddings or PROT_SOURCE.get(emb, PROT_SOURCE[None])
    return pp.format(ds=emb), mp.format(ds=emb)


def repeats(ds, regime, args):
    """Which repeats to run. `--folds` names them literally and therefore cannot be
    mixed across datasets -- m2or/inductive's repeats are the cold-molecule SEEDS
    42-46, so `--folds 1 2 3` would ask it for splits that do not exist. `--n-repeats`
    is the portable way to say "a cheaper slice": it takes the first N of whatever this
    (dataset, regime) actually uses."""
    if args.folds:
        return list(args.folds)
    reps = REPEATS[ds].get(regime, [1, 2, 3, 4, 5])
    return reps[:args.n_repeats] if args.n_repeats else reps


def _fmt(sec):
    sec = int(round(sec)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"


def _mat(emb, keys):
    if not len(keys):
        # `np.stack([])` raises. An empty split is legal -- some families ship no val --
        # and it must arrive downstream as a zero-row matrix of the right width, not as
        # an exception thrown from fold preparation for every arm at once.
        d = int(np.asarray(next(iter(emb.values()))).shape[-1])
        return np.empty((0, d), dtype=np.float32)
    return np.stack([emb[k] for k in keys]).astype(np.float32)


def _prepare(ds, args):
    """Pool + embeddings + coverage mask, once per process."""
    pairs = ofm_pairs(ds) if ds != "m2or" else full_full_pairs(pool_fold=args.pool_fold)
    pp, mp = paths(ds, args)
    mol = load_npz_dict(str(_root / mp))
    prot = load_npz_dict(str(_root / pp))
    cov = pairs["inchikey"].isin(mol).to_numpy() & pairs["receptor"].isin(prot).to_numpy()
    return pairs, mol, prot, cov


def _split(ds, regime, rep):
    """(train, val, test) row indices. M2OR keeps its splits in a persisted npz keyed
    by regime+repeat; the insects derive theirs from upstream's fold files."""
    if ds == "m2or":
        return load_split(FAMILY[ds][regime], int(rep))
    return ofm_indices(ds, FAMILY[ds][regime], int(rep))


def _fold_prep(ds, regime, fold, args, data):
    """Everything a fold needs, shared by every arm run on it."""
    pairs, mol, prot, cov = data
    ik, rc = pairs["inchikey"].to_numpy(), pairs["receptor"].to_numpy()
    lab = pairs["label"].to_numpy(np.float32)
    tr, va, te = (np.asarray(a)[cov[np.asarray(a)]]
                  for a in _split(ds, regime, fold))
    # Receptor order for the geometry readouts: the graph's own universe order, so
    # z_prot rows line up with the reference clouds without a second lookup.
    order = list(pd.unique(np.concatenate([rc[tr], rc[va], rc[te]])))
    rank = {r: i for i, r in enumerate(order)}
    # The functional reference: the TRAIN response matrix, receptors x train
    # odorants, row-centred. No test odorant enters it -- a diagnostic that peeked
    # would report the leak as a success.
    #
    # CAUTION on M2OR. There the matrix is SPARSE, so most cells are "not assayed"
    # rather than "no response", and the imputation below writes the global mean into
    # them. What is left is partly WHICH PAIRS WERE MEASURED -- assay design, not
    # binding. The `tested mask` control in mechanism_holdout measured that share at
    # 76-103% of the trained graph's own gain on M2OR. So on M2OR read the `fun`
    # geometry columns as an upper bound contaminated by design, and lean on the
    # prediction columns instead. On the complete insect matrices this does not arise;
    # on the SHRUNK insect panels (cc/hc_shrinked, *_shrinked50) it does, by
    # construction -- they carry a measured-cell mask exactly so they would.
    tr_mols = list(pd.unique(ik[tr]))
    mrank = {m: i for i, m in enumerate(tr_mols)}
    R = np.full((len(order), len(tr_mols)), np.nan)
    R[[rank[r] for r in rc[tr]], [mrank[m] for m in ik[tr]]] = lab[tr]
    R = np.nan_to_num(R, nan=float(np.nanmean(R)) if np.isfinite(R).any() else 0.0)
    return {"pairs": pairs, "tr": tr, "va": va, "te": te,
            "y_tr": lab[tr], "y_va": lab[va], "y_te": lab[te],
            # group ids for the within-receptor / within-molecule scores, and the
            # TRAIN response for the binarisation cuts -- which must never be fit
            # on test rows, or the label definition itself sees the held-out data
            "rec_tr": rc[tr], "mol_tr": ik[tr],
            "rec_va": rc[va], "mol_va": ik[va],
            "rec_te": rc[te], "mol_te": ik[te],
            "Xm_tr": _mat(mol, ik[tr]), "Xm_va": _mat(mol, ik[va]),
            "Xm_te": _mat(mol, ik[te]),
            "Xp_tr": _mat(prot, rc[tr]), "Xp_va": _mat(prot, rc[va]),
            "Xp_te": _mat(prot, rc[te]),
            "order": order, "prank": rank,
            "ref": {"esm": _mat(prot, order).astype(np.float64),
                    "fun": R - R.mean(1, keepdims=True)}}


def _geometry(Z, P, n_perm):
    """RSA / CCA / Procrustes of the receptor cloud against both reference clouds,
    each as a raw value and as z against its own permutation null. The nulls are
    what make three measures on different scales comparable at all."""
    out = {}
    for ref, M in P["ref"].items():
        stats = geometry_nulls(Z, M, n_perm) if n_perm else {}
        for g in GEOMS:
            v = float(GEOMETRY[g](Z, M))
            out[f"{g}_{ref}"] = v
            if g in stats:
                mu, sd = stats[g]
                out[f"{g}_{ref}_z"] = float((v - mu) / sd) if sd > 1e-12 else np.nan
    return out


def _row(arm, alpha, fold, seed, **rest):
    return {"arm": arm, "alpha": np.nan if alpha is None else float(alpha),
            "fold": int(fold), "seed": int(seed), "status": "ok", **rest}


def _score(P, pred, task, full=True):
    """Every metric the task admits, not just the headline four or five.

    On the continuous insect panels that means the pooled regression scores plus
    the binary battery after binarising the response at `rec0` -- above each
    receptor's own TRAIN centre, the same convention the graph's edge signs use.
    Twelve columns instead of five. On m2or it adds precision and recall, which
    were always computed and then dropped on the way into the row.

    Which of them a table reads is a decision for the reader; recomputing any of
    them is a decision for a GPU, so they are all written now. `TASK_METRICS`
    stays the short list the progress line shows."""
    if not full:
        return {k: float(v) for k, v in METRIC_FNS[task](P["y_te"], pred).items()}
    if task == "regression":
        m = METRICS_FULL[task](P["y_te"], pred, rec_te=P["rec_te"], mol_te=P["mol_te"],
                               y_tr=P["y_tr"], rec_tr=P["rec_tr"])
    else:
        m = METRICS_FULL[task](P["y_te"], pred, rec_te=P["rec_te"], mol_te=P["mol_te"])
    return {k: float(v) for k, v in m.items()}


def _score_split(P, pred, task, split):
    """`_score` on one split. The metric battery is written against the "test" keys, so
    the split's own labels and group ids are swapped in rather than the battery being
    duplicated -- one definition of every metric, for every split."""
    yk, rk, mk = SPLIT_KEYS[split]
    Q = dict(P)
    Q["y_te"], Q["rec_te"], Q["mol_te"] = P[yk], P[rk], P[mk]
    return _score(Q, pred, task)


def dump_file(args, ds, regime, arm, alpha, fold, seed):
    """Where one cell's npz lives. One definition for the writer and the backfill."""
    a = "None" if alpha is None else f"{float(alpha):g}"
    m = out_path(ds, regime, args)
    return (m.parent / "dumps" / m.stem.replace("metrics_", "")
            / f"{arm}_a{a}_f{fold}_s{seed}.npz")


def _dump(args, ds, regime, arm, alpha, fold, seed, merge=False, **arrays):
    """One npz per cell, keyed by everything that changes what is in it.

    The key matters more than it looks. The extractor's own checkpointing writes
    `gnn_{name}_model{m}.pt`, and `name` is "cls" in every cell of this grid --
    one directory would have the first cell's weights silently reused by the
    other 719. Keying on (arm, alpha, fold, seed) under the run's own stem makes
    that class of mistake impossible here.

    `merge=True` is the backfill's mode: keys already in the file are KEPT and only new
    ones are added. A head fitted later must not replace the receptor cloud or the
    predictions that the rows already on disk were computed from. Written to a temp
    file and moved into place, so a kill mid-write cannot leave half an npz."""
    if not arrays:
        return
    f = dump_file(args, ds, regime, arm, alpha, fold, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    if merge and f.exists():
        with np.load(f) as old:
            kept = {k: old[k] for k in old.files}
        arrays = kept | {k: v for k, v in arrays.items() if k not in kept}
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(f)


def _baseline_rows(fold, seed, P, args):
    """The two references the graph is judged against, on this fold's own rows.

    `naive` is the constant train mean: under regression that is upstream's own naive
    baseline and the only thing that makes an R2 near zero readable; under
    classification the same constant is the class prevalence, i.e. AUROC 0.5 and the
    AUPRC floor. `naive` ignores the seed -- a constant has no randomness -- but is
    still written per seed so every arm has the same row count.

    On the seed itself: 42 is the default because under `--regime ofm` (and full_full)
    `train_ensemble_boost.py` calls `run_ensemble` WITHOUT a `seed=`, so it keeps that
    function's own default of 42 and hands the same 42 to the extractor and to
    `fit_boost` on every fold -- only the split moves. Every cc/hc number in the
    tables was produced that way, and `fit_boost` draws subsample=0.8/colsample=0.8
    from `random_state`, so a different seed shifts R2 by up to 0.045 on one fold.
    That is what made this sweep's first `boost_full` read 0.501 against the table's
    0.516. Extra seeds therefore ADD to the seed-42 row, they do not replace it."""
    task = TASK[args._ds]
    rows = []
    want = splits_wanted(args, P)
    X = {s: np.concatenate([P[f"Xp_{k}"], P[f"Xm_{k}"]], 1)
         for s, k in (("train", "tr"), ("val", "va"), ("test", "te")) if s in want}
    t0 = time.time()
    est = fit_boost(X["train"] if "train" in X
                    else np.concatenate([P["Xp_tr"], P["Xm_tr"]], 1),
                    P["y_tr"], seed=seed, task=task)
    t_head = time.time() - t0
    base = dict(n_receptors=len(P["order"]), mol_source=args.mol_source,
                t_graph=0.0, t_head=t_head, **provenance(args))
    for s in want:
        rows.append(_row("boost_full", None, fold, seed, split=s,
                         combo=REF_COMBO["boost_full"],
                         n_rows=len(P[SPLIT_KEYS[s][0]]), **base,
                         **_score_split(P, predict_scores(est, X[s], task), task, s)))
    for s in want:
        y = P[SPLIT_KEYS[s][0]]
        const = np.full(len(y), float(P["y_tr"].mean()), dtype=np.float32)
        rows.append(_row("naive", None, fold, seed, split=s, n_rows=len(y),
                         combo=REF_COMBO["naive"],
                         **(base | dict(t_head=0.0)),
                         **_score_split(P, const, task, s)))
    pred = predict_scores(est, X["test"], task)
    # boost has no receptor cloud, but its per-pair predictions are half of every
    # stratified comparison against the graph, so they are dumped alongside
    if args.dump_predictions:
        extra = {}
        if "val" in X:
            # the same head on the val rows: without them the reference arm cannot take
            # part in a threshold chosen on validation, and a threshold that only some
            # arms get is worse than none at all
            extra = dict(pred_va=np.asarray(predict_scores(est, X["val"], task), np.float32),
                         y_val=np.asarray(P["y_va"], np.float32),
                         receptor_val=np.asarray(P["rec_va"], dtype=object).astype("U"),
                         inchikey_val=np.asarray(P["mol_va"], dtype=object).astype("U"))
        _dump(args, args._ds, args._regime, "boost_full", None, fold, seed,
              pred=np.asarray(pred, np.float32), y_true=np.asarray(P["y_te"], np.float32),
              receptor=np.asarray(P["rec_te"], dtype=object).astype("U"),
              inchikey=np.asarray(P["mol_te"], dtype=object).astype("U"), **extra)
    return rows


def _train_graph(arm, alpha, fold, seed, ds, P, args):
    """Train one graph. ({"tr","va","te"} -> per-pair receptor vectors, extractor, sec)."""
    task = TASK[ds]
    pp, mp = paths(ds, args)
    dial = getattr(args, "dial", "gate")
    knob = ({"alpha": alpha} if dial == "gate" else
            {"prot_mix": alpha, "mix_seed": args.mix_seed,
             "mix_renorm": not args.no_mix_renorm})
    ext = GnnSignedExtractor(
        name="cls", protein_path=pp, molecule_path=mp, **VARIANTS[args._variant],
        task=task, n_models=args.n_models, epochs=args.epochs, emit="prot",
        # the v9 dial replaces the node features itself, so `onehot_nodes` must be off
        # there -- its rho=0 end IS the one-hot arm, and the extractor refuses both
        onehot_nodes=(args.nodes == "onehot" and dial == "gate"),
        deterministic_init=args.seed_graph,
        # The GraphSAGE regime, off unless asked (see --fanout). A root produced
        # without these flags is bit-identical to one produced before they existed.
        # `--fanout 0 0` is how sampling is turned off; a zero entry would be
        # refused by the extractor, so it is translated here rather than there.
        fanout=tuple(f for f in (getattr(args, "fanout", None) or ()) if f > 0),
        normalize_layers=bool(getattr(args, "normalize_layers", True)),
        layers=int(getattr(args, "layers", 2)), **knob)
    t0 = time.time()
    Zp_tr, Zp_va, Zp_te = ext.fit_transform(P["pairs"], P["tr"], P["va"], P["te"], seed)
    return {"tr": Zp_tr, "va": Zp_va, "te": Zp_te}, ext, time.time() - t0


def _z_from_dump(path, P):
    """Per-pair receptor vectors for every split, rebuilt from a cell's dumped cloud.
    (dict or None, reason).

    Lossless under `emit="prot"`: the per-pair feature IS the receptor's row of z_prot,
    and the dump holds exactly one row per receptor. That is an argument rather than a
    proof, which is why `_verify_dump` runs before anything is fitted on it."""
    if not path.exists():
        return None, f"no dump at {path.name}"
    with np.load(path) as z:
        if "z_prot" not in z.files or "receptors" not in z.files:
            return None, f"{path.name} holds no z_prot (a --no-dump-embeddings run?)"
        Z, recs = z["z_prot"], [str(r) for r in z["receptors"]]
    row = {r: i for i, r in enumerate(recs)}
    out = {}
    for k in ("tr", "va", "te"):
        idx = [row.get(str(r)) for r in P[f"rec_{k}"]]
        if any(i is None for i in idx):
            return None, f"{path.name}: a receptor of this fold's {k} split is not in it"
        out[k] = Z[np.asarray(idx, dtype=np.int64)].astype(np.float32)
    return out, ""


def _head_features(combo, Z, P, k):
    """One head's input on one split, blocks in the order the combo names them."""
    if combo == "cls+mol":
        blocks = (Z, P[f"Xm_{k}"])
    elif combo == "cls+prot+mol":
        blocks = (Z, P[f"Xp_{k}"], P[f"Xm_{k}"])
    else:
        raise ValueError(f"unknown graph combo {combo!r}; the sweep fits {GRAPH_COMBOS}")
    return np.concatenate(blocks, 1)


def _cloud(P, Zs):
    """One receptor, one row, in the universe order the reference clouds are in.

    The per-pair features repeat the receptor vector, so this collapses them. All three
    splits are walked -- a receptor that appears only in val would otherwise be missing
    and silently shift every row below it."""
    seen = {}
    for k in ("tr", "va", "te"):
        for r, v in zip(P[f"rec_{k}"], Zs[k]):
            seen.setdefault(r, v)
    missing = [r for r in P["order"] if r not in seen]
    Z = np.stack([seen[r] for r in P["order"] if r in seen]).astype(np.float64)
    return Z, missing


def _verify_dump(Zs, P, seed, task, expect):
    """Refit a head that is ALREADY recorded, on the dumped cloud, and compare its test
    metric of record with the recorded one. (ok, note).

    No recorded head means nothing to check against, and an unchecked dump is not used:
    the backfill then retrains, which costs time and never costs correctness."""
    if not expect:
        return False, "no recorded head to verify the dump against"
    combo, rec = next(iter(expect.items()))
    m = OF_RECORD[task]
    if m not in rec or not np.isfinite(rec[m]):
        return False, f"the recorded {combo} row carries no {m}"
    est = fit_boost(_head_features(combo, Zs["tr"], P, "tr"), P["y_tr"],
                    seed=seed, task=task)
    got = _score_split(P, predict_scores(est, _head_features(combo, Zs["te"], P, "te"),
                                         task), task, "test")[m]
    gap = abs(float(got) - float(rec[m]))
    return gap <= DUMP_TOL, f"the dump reproduces the recorded {combo} test {m} to {gap:.1e}"


def _graph_rows(arm, alpha, fold, seed, ds, P, args, spec=None):
    """One graph -> every head asked for -> metrics + geometry, a row per (head, split).

    A NORMAL job (`spec["fill"]` false) trains the graph and fits every head in
    `spec["combos"]` on it. A BACKFILL job is a cell whose graph was trained before and
    which already has some head on disk; it is asked only for the missing heads, and
    tries the dump first -- see TWO HEADS in the module docstring for the order and the
    `z_source` values."""
    spec = spec or {}
    task = TASK[ds]
    regime = args._regime
    combos = tuple(spec.get("combos") or combos_wanted(args))
    fill = bool(spec.get("fill"))
    want = splits_wanted(args, P)

    Zs, ext, t_graph, source = None, None, 0.0, "trained"
    if fill and getattr(args, "reuse_dumps", True):
        Zs, note = _z_from_dump(dump_file(args, ds, regime, arm, alpha, fold, seed), P)
        if Zs is not None:
            ok, note = _verify_dump(Zs, P, seed, task, spec.get("expect"))
            if ok:
                source = "dump"
            else:
                Zs = None
        if Zs is None:
            print(f"  backfill {arm} a={alpha} f{fold} s{seed}: {note} -- training the "
                  f"graph again", flush=True)
    if Zs is None:
        Zs, ext, t_graph = _train_graph(arm, alpha, fold, seed, ds, P, args)
        source = "retrained" if fill else "trained"

    Z, missing = _cloud(P, Zs)
    inherit = spec.get("inherit") or {}
    inherited_geo = {k: v for k, v in inherit.items() if k != "k_pca"}
    if source == "dump" and inherited_geo:
        geo = inherited_geo
    else:
        geo = {} if missing else _geometry(Z, P, args.n_perm)
    k = getattr(ext, "_k_pca", None) if ext is not None else inherit.get("k_pca")
    k_pca = int(k) if k is not None and np.isfinite(float(k)) else 0

    dial = getattr(args, "dial", "gate")
    base = dict(n_receptors=len(P["order"]), k_pca=k_pca, variant=args._variant,
                mol_source=args.mol_source, nodes=args.nodes, dial=dial,
                mix_seed=(args.mix_seed if dial == "nodes" else ""),
                seeded_graph=bool(args.seed_graph), z_source=source,
                # Stamped per row, not just printed: a root that cannot say whether it
                # was trained in the sampled regime is two different models in one CSV
                # as soon as someone tops it up with different flags.
                fanout="-".join(str(f) for f in
                                (getattr(args, "fanout", None) or ()) if f > 0),
                normalize_layers=bool(getattr(args, "normalize_layers", True)),
                t_graph=t_graph, **provenance(args), **geo)
    rows, dump = [], {}
    for combo in combos:
        t1 = time.time()
        # ONE fit per head, scored on every split. Refitting per split would be a
        # different model per column and the val number would stop being about the
        # reported one.
        est = fit_boost(_head_features(combo, Zs["tr"], P, "tr"), P["y_tr"],
                        seed=seed, task=task)
        t_head = time.time() - t1
        pred = {s: predict_scores(est, _head_features(combo, Zs[SPLIT_SHORT[s]], P,
                                                      SPLIT_SHORT[s]), task)
                for s in want}
        # The geometry is a property of the CELL, not of a split or a head -- it is
        # measured on the receptor cloud. Repeated on every row so one line of the dump
        # is self-contained.
        rows += [_row(arm, alpha, fold, seed, split=s, combo=combo,
                      n_rows=len(P[SPLIT_KEYS[s][0]]), t_head=t_head, **base,
                      **_score_split(P, pred[s], task, s))
                 for s in want]
        if args.dump_predictions:
            dump[PRED_KEY[combo]] = np.asarray(pred["test"], np.float32)
            if "val" in pred:
                dump[VAL_PRED_KEY[combo]] = np.asarray(pred["val"], np.float32)

    if args.dump_predictions:
        dump |= dict(y_true=np.asarray(P["y_te"], np.float32),
                     receptor=np.asarray(P["rec_te"], dtype=object).astype("U"),
                     inchikey=np.asarray(P["mol_te"], dtype=object).astype("U"))
        if "val" in want:
            dump |= dict(y_val=np.asarray(P["y_va"], np.float32),
                         receptor_val=np.asarray(P["rec_va"], dtype=object).astype("U"),
                         inchikey_val=np.asarray(P["mol_va"], dtype=object).astype("U"))
    if args.dump_embeddings and not missing and source != "dump":
        # the receptor cloud the geometry was measured on, in universe order. 1.3 MB
        # on m2or, 50 KB on the insects -- against ~6 MB for the weights, and this is
        # what every downstream geometry question and every backfill consumes
        dump |= dict(z_prot=Z.astype(np.float32),
                     receptors=np.asarray(P["order"], dtype=object).astype("U"))
    _dump(args, ds, regime, arm, alpha, fold, seed, merge=fill, **dump)
    return rows


def _failed(job, err):
    """One failed TEST row per head the job owed, so the resume and the progress count
    see every head that did not land -- not one row standing in for two."""
    arm, alpha, fold, seed = job[:4]
    spec = job[4] if len(job) > 4 else {}
    heads = [None] if arm == "baselines" else list(spec.get("combos") or GRAPH_COMBOS)
    out = []
    for c in heads:
        r = _row(arm, alpha, fold, seed, split="test",
                 **{k: float("nan") for k in TASK_METRICS["regression"]},
                 **{k: float("nan") for k in TASK_METRICS["classification"]})
        if c is not None:
            r["combo"] = c
        r["status"] = f"failed: {err}"
        out.append(r)
    return out


def _run_job(job, ds, regime, args, cache, data):
    arm, alpha, fold, seed = job[:4]
    spec = job[4] if len(job) > 4 else {}
    # The fold prep is seed-independent (splits, embeddings, the response matrix), so
    # it is cached by fold alone and shared by every seed a worker happens to draw.
    if fold not in cache:
        cache[fold] = _fold_prep(ds, regime, fold, args, data)
    P = cache[fold]
    if arm == "baselines":
        return _baseline_rows(fold, seed, P, args)
    return _graph_rows(arm, alpha, fold, seed, ds, P, args, spec)


def _worker(job_q, res_q, ds, regime, args, wid=0, log_dir=None):
    """Persistent GPU-pinned worker; `worker_done` from `finally` so a crash cannot
    leave the parent blocked forever waiting for a row that will never come.

    The extractor prints several lines per cell -- edge counts, the gate's rank, the
    node swap. With a dozen workers on one terminal that is the wall of log the
    dashboard exists to replace, so it is redirected to one file per worker: still
    there for a post-mortem, no longer between the reader and the numbers."""
    if log_dir is not None:
        log_dir = pathlib.Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        sys.stdout = open(log_dir / f"worker{wid}.log", "a", buffering=1,
                          encoding="utf-8")
        sys.stderr = sys.stdout
    try:
        data, cache = _prepare(ds, args), {}
        while True:
            job = job_q.get()
            if job is None:
                break
            res_q.put(("start", (wid, job)))
            try:
                for row in _run_job(job, ds, regime, args, cache, data):
                    res_q.put(("row", (wid, row)))
            except Exception as e:                  # noqa: BLE001 -- one cell must not kill the sweep
                for row in _failed(job, e):
                    res_q.put(("row", (wid, row)))
    finally:
        res_q.put(("worker_done", wid))


def key(arm, alpha, fold, seed, combo=None):
    """The resume identity of one head on one cell. Everything that changes what is
    computed and is NOT already fixed by the filename has to be in here, or a second
    invocation reads a finished file and silently reports the first one's numbers.

    A missing or blank `combo` is what every row written before the column looks like,
    and it means the one construction that arm had then."""
    if combo is None or (not isinstance(combo, str) and pd.isna(combo)) or combo == "":
        combo = REF_COMBO.get(arm, LEGACY_COMBO)
    return (arm, "" if alpha is None else round(float(alpha), 6), int(fold), int(seed),
            str(combo))


def out_path(ds, regime, args):
    """What goes in the FILENAME and what goes in a COLUMN. Filename: only the axes a
    reader must be able to pick a series by without opening it -- the edge variant
    (m2or only, where both are live), the node features, and the molecule source. GIN
    is untagged so the files written before that flag existed stay addressable.
    Column: everything else, the seed included, so one file accumulates the whole seed
    grid and stays resumable across separate invocations."""
    variant = args.variant or DEFAULT_VARIANT[ds]
    # The v9 dial gets its own tag, and it is not optional: `alpha` means the OPPOSITE
    # thing on the two dials (v8 runs structure -> function as it rises, v9 runs
    # function -> structure), so a file that mixed them would be unreadable and would
    # look fine.
    tag = "" if getattr(args, "dial", "gate") == "gate" else "_nodedial"
    tag += "" if args.nodes == "esm" or getattr(args, "dial", "gate") == "nodes" \
        else f"_{args.nodes}"
    if args.mol_source != UNTAGGED_MOL:
        tag = f"_{args.mol_source}{tag}"
    if ds == "m2or":
        tag = f"_{variant}{tag}"
    return pathlib.Path(args.out or (_root / "results/graph/v8_alpha_gate")) / \
        f"metrics_{ds}_{FAMILY[ds][regime]}{tag}.csv"


def sibling_paths(ds, regime, args):
    """The three files one run writes, from ONE computation:

      metrics_*.csv       TEST rows, the schema every existing reader already parses
      val_metrics_*.csv   the same rows scored on VALIDATION -- what alpha may be
                          chosen on, and the same filename the old rescore produced,
                          so `alpha_grid.load(split="val")` needs no change
      records_*.csv       EVERY row: train, val and test, with timings, sizes,
                          geometry and provenance. The full dump; the other two are
                          views of it.

    Three files rather than one long frame because the first two are contracts with
    code that already exists, and the third is a contract with analysis that does not
    exist yet -- which is exactly why it carries everything.
    """
    m = out_path(ds, regime, args)
    stem = m.stem.replace("metrics_", "")
    return m, m.parent / f"val_metrics_{stem}.csv", m.parent / f"records_{stem}.csv"


def load_done(rec_out, out, args):
    """(record rows already on disk, the CELLS they cover).

    Resume reads the RECORDS file, because that is the one holding every split: a cell
    present in metrics_*.csv but absent from records_*.csv has no val row and no train
    row, so treating it as done would leave the dump permanently ragged.

    That is also why an old directory is refused rather than silently extended. A sweep
    run before this file existed has test rows and nothing else; continuing into it
    would produce a records file covering only the cells that happened to be missing,
    which is worse than either recomputing or starting clean.

    A file written before seeds existed holds exactly one seed, 42 -- the ensembler's
    default, which is what those rows were produced at. Reading them as 42 is what lets
    an old series be EXTENDED with more seeds instead of recomputed.
    """
    if args.force:
        return [], set()
    if not rec_out.exists():
        if out.exists():
            raise SystemExit(
                f"{out.name} exists but {rec_out.name} does not: this directory holds a "
                f"sweep from before the full dump, so its cells have no val or train "
                f"rows.\n  Point --out at a new directory to build the dump cleanly, or "
                f"pass --force to recompute in place (which OVERWRITES {out.name}).\n"
                f"  To add val to the old run without recomputing anything:\n"
                f"    python scripts/analysis/val_rescore.py --root {out.parent}")
        return [], set()
    prev = pd.read_csv(rec_out)
    if "seed" not in prev.columns:
        prev["seed"] = 42
    prev = prev.assign(seed=prev["seed"].fillna(42).astype(int))
    if "split" not in prev.columns:
        prev = prev.assign(split="test")
    # `--seed-graph` is the one axis that is NOT in the filename, so nothing but this
    # check stands between a resume and a records file holding two different kinds of
    # row under one name. Half a grid with a seeded graph init and half without is not
    # a grid: the seed column would mean something different depending on when the row
    # was computed, and no reader could tell.
    if "seeded_graph" in prev.columns:
        was = set(prev["seeded_graph"].dropna().astype(bool))
        now = bool(args.seed_graph)
        if was and was != {now}:
            raise SystemExit(
                f"{rec_out.name} holds rows with seeded_graph={sorted(was)} and this "
                f"run has --seed-graph {'on' if now else 'off'}.\n"
                f"  Those are two different series: with the flag the graph's init "
                f"comes from --seeds, without it from torch's global RNG.\n"
                f"  Add or drop --seed-graph to match, or point --out at a new "
                f"directory.")
    cells = {key(r["arm"], None if pd.isna(r["alpha"]) else r["alpha"],
                 r["fold"], r["seed"], r.get("combo"))
             for _, r in prev[prev["split"].astype(str) == "test"].iterrows()}
    return prev.to_dict("records"), cells


def known_cells(rows):
    """What is already recorded about each graph CELL, per head: its test row.

    A backfill reads two things from it -- the metric a dump has to reproduce before it
    is trusted, and the geometry, which belongs to the cloud and not to the head."""
    out = {}
    for r in rows:
        if str(r.get("split", "test")) != "test" or r.get("arm") in REF_COMBO:
            continue
        if str(r.get("status", "ok")).startswith("failed"):
            continue
        a = r.get("alpha")
        k = key(r["arm"], None if a is None or pd.isna(a) else a, r["fold"], r["seed"],
                r.get("combo"))
        out.setdefault(k[:4], {})[k[4]] = r
    return out


def plan(reps, args, done, known=None):
    """The work still to do, seed-major so a partial sweep is a whole seed rather than a
    ragged slice of every one.

    A job is (arm, alpha, fold, seed, spec). For a graph cell `spec["combos"]` holds the
    heads still missing. If some OTHER head of the cell is already on disk the job is a
    BACKFILL (`spec["fill"]`), and `known` -- from `known_cells` -- supplies the recorded
    row a dump must reproduce (`expect`) and the geometry it may inherit (`inherit`)."""
    want = combos_wanted(args)
    known = known or {}
    jobs = []
    for s in args.seeds:
        for f in reps:
            if not all(key(a, None, f, s) in done for a in ("boost_full", "naive")):
                jobs.append(("baselines", None, f, s, {}))
            if args.baselines_only:
                continue
            cells = ([("graph_legacy", None)] if args.legacy else []) + \
                [("gate", float(a)) for a in (args.alphas if args.gate else [])]
            for arm, a in cells:
                missing = tuple(c for c in want if key(arm, a, f, s, c) not in done)
                if not missing:
                    continue
                have = [c for c in GRAPH_COMBOS if key(arm, a, f, s, c) in done]
                spec = {"combos": missing, "fill": bool(have)}
                rec = known.get(key(arm, a, f, s)[:4], {})
                ref = next((c for c in have if c in rec), None)
                if ref is not None:
                    spec["expect"] = {ref: {m: float(v) for m, v in rec[ref].items()
                                            if m in OF_RECORD.values() and pd.notna(v)}}
                    spec["inherit"] = {c: v for c, v in rec[ref].items()
                                       if _is_cell_col(c)}
                jobs.append((arm, a, f, s, spec))
    return jobs


def n_heads(jobs):
    """Progress is counted in HEADS, not jobs: one graph training can land two."""
    return sum(len(j[4].get("combos", ())) if len(j) > 4 else 1
               for j in jobs if j[0] != "baselines")


def workers_wanted(args, gpus):
    """How many trainings run at once.

    `--per-gpu` is the flag to reach for: a single graph training leaves most of a
    modern card idle, both in memory and in occupancy, so the useful question is how
    many fit on one card rather than how many cards there are. `--max-parallel` still
    works and still means a total, for the runs already written against it."""
    if args.per_gpu:
        return max(1, args.per_gpu * max(len(gpus), 1))
    return max(1, args.max_parallel)


def sweep(ds, regime, args, dash=None):
    args._ds, args._variant = ds, (args.variant or DEFAULT_VARIANT[ds])
    args._regime = regime
    reps = repeats(ds, regime, args)
    out, val_out, rec_out = sibling_paths(ds, regime, args)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, done = load_done(rec_out, out, args)
    jobs = plan(reps, args, done, known_cells(rows))
    n_fill = sum(1 for j in jobs if j[0] != "baselines" and j[4].get("fill"))

    def flush():
        """One stream, three views. Written whenever a cell completes, so a kill loses
        at most the cell in flight and never leaves the three disagreeing.

        Defined before the early return on purpose: reopening a finished directory then
        rebuilds metrics_/val_metrics_ from the records file, which is the repair for a
        run killed between the two writes."""
        if not rows:
            return
        rec = pd.DataFrame(rows)
        if "split" not in rec.columns:
            rec = rec.assign(split="test")
        for path, want in ((out, "test"), (val_out, "val"), (rec_out, None)):
            d = rec if want is None else rec[rec["split"].astype(str) == want]
            if want is not None:
                d = d.drop(columns=["split"])
            if d.empty:
                continue
            tmp = path.with_suffix(".tmp.csv")
            d.to_csv(tmp, index=False)
            tmp.replace(path)

    pp, mp = paths(ds, args)
    _fan = tuple(f for f in (getattr(args, "fanout", None) or ()) if f > 0)
    _norm = bool(getattr(args, "normalize_layers", True))
    ends = ("a=0 structure alone -> a=1 the graph alone" if args.dial == "gate"
            else "a=0 receptor identity alone -> a=1 the legacy graph (ESM nodes)")
    print(f"\n=== {ds.upper()} / {regime} ({FAMILY[ds][regime]}) ===\n"
          f"    dial {args.dial}: {ends}\n"
          f"    repeats {reps}  seeds {args.seeds}  alphas {args.alphas}  "
          f"legacy {args.legacy}\n"
          f"    task {TASK[ds]}  nodes {args.nodes}  variant {args._variant} "
          f"{VARIANTS[args._variant]}\n"
          f"    mol {args.mol_source}: {mp.rsplit('/', 1)[-1]}   "
          f"prot: {pp.rsplit('/', 1)[-1]}\n"
          f"    regime {'sampled ' + '-'.join(map(str, _fan)) if _fan else 'full-neighbourhood'}"
          f"{', L2-normalised per layer' if _norm else ', un-normalised'}\n"
          f"    graph init {'SEEDED from --seeds' if args.seed_graph else 'unseeded (global RNG)'}"
          f"   splits scored: {'train+' if args.score_train else ''}val+test\n"
          f"    heads {', '.join(combos_wanted(args))}   backfill "
          f"{'from dumps, verified' if getattr(args, 'reuse_dumps', True) else 'by retraining'}\n"
          f"    {len(jobs)} jobs, {n_fill} of them adding a head to a graph already on "
          f"disk ({len(done)} heads done)  ->  {out.name}, "
          f"{val_out.name}, {rec_out.name}", flush=True)
    if not jobs:
        flush()
        return out

    heavy = n_heads(jobs)
    t0, state = time.time(), {"n": 0}
    seen_rows = {(key(r["arm"], None if pd.isna(r.get("alpha")) else r.get("alpha"),
                     r["fold"], r["seed"], r.get("combo")), str(r.get("split", "test")))
                 for r in rows}
    if dash is not None:
        dash.set_stage(f"{ds}/{regime} {args.mol_source}/{args.nodes} -- "
                       f"{heavy} heads, {len(done)} already on disk")

    def record(row):
        k = key(row["arm"], None if pd.isna(row["alpha"]) else row["alpha"],
                row["fold"], row["seed"], row.get("combo"))
        split = str(row.get("split", "test"))
        if (k, split) in seen_rows:
            return
        rows.append(row); seen_rows.add((k, split))
        # a CELL is finished when its test row lands: that is when the three files are
        # consistent, and it is the granularity `plan` resumes at
        if split != "test":
            return
        done.add(k)
        flush()
        if row["arm"] in ("boost_full", "naive", "baselines"):
            tag = f"[{row['arm']}]"
        else:
            state["n"] += 1
            el = time.time() - t0
            tag = (f"[{state['n']}/{heavy} {_fmt(el)} "
                   f"ETA {_fmt(el / state['n'] * (heavy - state['n']))}]")
        shown = ("R2", "Spearman") if TASK[ds] == "regression" else ("AUROC", "AUPRC")
        failed = str(row["status"]).startswith("failed")
        body = (row["status"] if failed
                else " ".join(f"{m}={row[m]:+.3f}" for m in shown)
                + "".join(f"  {g}/{r}={row.get(f'{g}_{r}_z', float('nan')):+.1f}"
                          for r in REFS for g in ("rsa",)))
        a = "" if pd.isna(row["alpha"]) else f"a={row['alpha']:.2f}"
        src = row.get("z_source", "trained")
        head = ("" if row["arm"] in REF_COMBO or row["arm"] == "baselines" else
                f" [{row.get('combo', LEGACY_COMBO)}"
                f"{'' if src in (None, 'trained') else ', ' + str(src)}]")
        label = (f"s{row['seed']} f{row['fold']} {row['arm']}"
                 f"{(' ' + a) if a else ''}{head}")
        if dash is None:
            print(f"  {label:<32} {body}  {tag}", flush=True)
        elif failed:
            dash.note(f"{ds}/{regime} {label}: {row['status'][:70]}")
        else:
            dash.last = f"{label}  {body}"
            dash.render()
        if dash is not None and row["arm"] not in ("boost_full", "naive", "baselines"):
            dash.done += 1              # owned here, so the serial path counts too

    if workers_wanted(args, args.gpus or visible_gpus() or [0]) <= 1:
        data, cache = _prepare(ds, args), {}
        for job in jobs:
            try:
                for row in _run_job(job, ds, regime, args, cache, data):
                    record(row)
            except Exception as e:                  # noqa: BLE001
                for row in _failed(job, e):
                    record(row)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        job_q, res_q = ctx.Queue(), ctx.Queue()
        gpus = args.gpus or visible_gpus() or [0]
        n = min(workers_wanted(args, gpus), len(jobs))
        for j in jobs:
            job_q.put(j)
        for _ in range(n):
            job_q.put(None)
        placement = plan_placement(gpus, n)
        log_dir = out.parent / "logs" if dash is not None else None
        procs = []
        for i in range(n):
            # CUDA_VISIBLE_DEVICES is read by the child at import; the parent must set
            # it before start() and must never touch CUDA itself
            os.environ["CUDA_VISIBLE_DEVICES"] = str(placement[i])
            p = ctx.Process(target=_worker,
                            args=(job_q, res_q, ds, regime, args, i, log_dir))
            p.start(); procs.append(p)
            if dash is not None:
                dash.bind(i, placement[i])
            else:
                print(f"    worker {i} -> GPU {placement[i]}", flush=True)
        import queue as _queue
        alive, seen_done = n, set()
        while alive:
            try:
                kind, payload = res_q.get(timeout=30)
            except _queue.Empty:
                # `finally` in the worker covers an exception; it does NOT cover a
                # process killed outright. Raising --per-gpu makes that a live
                # possibility, and a blocking get() would hang the sweep on it.
                dead = [i for i, pr in enumerate(procs)
                        if not pr.is_alive() and i not in seen_done]
                for i in dead:
                    seen_done.add(i)
                    alive -= 1
                    if dash is not None:
                        dash.running.pop(i, None)
                        dash.note(f"worker {i} died without finishing "
                                  f"(exit {procs[i].exitcode}) -- its cells stay "
                                  f"unwritten and a rerun will pick them up")
                    else:
                        print(f"  !! worker {i} died (exit {procs[i].exitcode})",
                              flush=True)
                continue
            if kind == "worker_done":
                seen_done.add(payload)
                alive -= 1
            elif kind == "start":
                wid, job = payload
                arm, alpha, fold, seed = job[:4]
                lab = ("base" if arm == "baselines" else
                       (f"a{alpha:.2f}" if alpha is not None else "legacy"))
                if len(job) > 4 and job[4].get("fill"):
                    lab += " +head"
                if dash is not None:
                    dash.start_job(wid, f"{lab} f{fold}")
            else:
                wid, row = payload
                if dash is not None:
                    dash.running.pop(wid, None)   # the counter lives in record()
                record(row)
        for p in procs:
            p.join()
    flush()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", default=["hc", "cc"],
                    choices=sorted(FAMILY),
                    help="cc/hc are the continuous insect panels (regression); m2or is "
                         "the sparse binary pool (classification, AUROC/AUPRC/MCC/F1)")
    ap.add_argument("--variant", choices=list(VARIANTS), default=None,
                    help="MP-edge variant. Default per dataset: q99greedy on m2or (the "
                         "graph its tables stand on), q0cov on the insects (their complete "
                         "matrix leaves the quantile nothing to cut). On m2or the variant "
                         "is part of the output filename, so both can coexist")
    ap.add_argument("--regime", nargs="+", default=["transductive", "inductive"],
                    choices=["transductive", "inductive", "cluster70", "butina60", "hdbscan"],
                    help="the two PRIMARY regimes. The ligand-class holdout "
                         "(special-inductive) lives in mechanism_holdout.py")
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--folds", type=int, nargs="+", default=None,
                    help="repeats to run. Default: folds 1-5, except m2or/inductive "
                         "whose repeats are the cold-molecule seeds 42-46")
    ap.add_argument("--n-repeats", type=int, default=None,
                    help="run only the first N repeats of whatever this (dataset, "
                         "regime) uses -- folds 1..N on most, cold-molecule seeds "
                         "42..42+N-1 on m2or/inductive. Prefer this over --folds when "
                         "several datasets are in one invocation")
    ap.add_argument("--pool-fold", type=int, default=1,
                    help="m2or only: which LORaX fold reconstructs the pool")
    ap.add_argument("--legacy", action="store_true",
                    help="also run the pre-v8 graph arm (alpha=None). Off by default: "
                         "with --seed-graph it is the same computation as the dial's "
                         "alpha=1 end and reruns it for nothing. Wanted for the "
                         "headline table's `legacy GNN` row, and as a one-off check "
                         "that rho=1 is the identity it claims")
    ap.add_argument("--no-gate", dest="gate", action="store_false",
                    help="skip every gate arm, leaving the baselines (plus legacy "
                         "if --legacy). The cheap shape for the headline table, where "
                         "the only graph rows wanted are the pre-v8 model and (with "
                         "--nodes onehot) a single alpha")
    ap.add_argument("--mol-source", nargs="+", dest="mol_sources",
                    choices=list(MOL_SOURCES), default=["chemberta"],
                    help="molecule embeddings -- the boost's molecular half AND the "
                         "graph's molecule node features. chemberta is the primary "
                         "source; gin is kept because the earlier series ran on it and "
                         "the paper reports both. Only gin is untagged in the filename. "
                         "Several may be given: each gets its own files, so one "
                         "invocation covers the whole grid")
    ap.add_argument("--prot-embeddings", default=None,
                    help="override; {ds} is filled in per dataset")
    ap.add_argument("--mol-embeddings", default=None,
                    help="override; also the graph's MP node features. Overrides "
                         "--mol-source for the PATH but not for the filename tag")
    ap.add_argument("--no-dump-embeddings", dest="dump_embeddings",
                    action="store_false",
                    help="skip the receptor cloud dump. It is ~1.3 MB per m2or cell "
                         "and 50 KB per insect one -- ~320 MB for the whole grid -- "
                         "and it is what every geometry question asked later needs, "
                         "so the default is to keep it")
    ap.add_argument("--no-dump-predictions", dest="dump_predictions",
                    action="store_false",
                    help="skip the per-pair prediction dump. ~50 MB for the grid, and "
                         "without it no analysis can be stratified by receptor or by "
                         "odorant after the fact -- only a rerun can")
    ap.add_argument("--layers", type=int, default=2, choices=[1, 2, 3, 4],
                    help="message-passing depth. 2 is the paper's model; 3/4 are the "
                         "depth ablation and need matching --fanout entries")
    ap.add_argument("--fanout", type=int, nargs="+", default=[25, 10],
                    metavar="L",
                    help="NEIGHBOUR SAMPLING, one entry per layer: keep at most this "
                         "many incoming edges per node, redrawn every epoch; inference "
                         "stays full-neighbourhood. GraphSAGE's own setting, 25 10, is "
                         "the default since 23.09.2026; `--fanout 0 0` turns sampling "
                         "off and gives the encoder every root before that date used. "
                         "For --layers 3 pass three entries, e.g. 25 10 10")
    ap.add_argument("--no-normalize-layers", dest="normalize_layers",
                    action="store_false",
                    help="do NOT L2-normalise node embeddings after every layer. The "
                         "normalisation is GraphSAGE's own and is on by default since "
                         "23.09.2026; this flag and `--fanout 0 0` together restore the "
                         "historical encoder")
    ap.add_argument("--n-models", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=900)
    ap.add_argument("--n-perm", type=int, default=200,
                    help="permutations per geometry null; 0 skips the nulls")
    ap.add_argument("--dial", choices=["gate", "nodes"], default="gate",
                    help="WHICH KNOB --alphas moves.\n"
                         "  gate  (v8) the graph's OUTPUT against a frozen ESM branch: "
                         "z_prot = (1-a)*frozen_SVD(ESM) + a*graph. a=0 is structure "
                         "alone, a=1 the graph alone. Use with --nodes onehot, which is "
                         "what makes a an honest fraction of structure.\n"
                         "  nodes (v9) the graph's INPUT: x_prot = mu + a*centred(ESM) "
                         "+ (1-a)*centred(one fixed near-orthogonal vector per "
                         "receptor). a=1 IS the legacy graph, a=0 is a graph over "
                         "receptor identity alone. NOTE THE DIRECTION IS REVERSED "
                         "relative to the gate, and --nodes is ignored because this "
                         "dial sets the node features itself")
    ap.add_argument("--mix-seed", type=int, default=0,
                    help="--dial nodes: which draw of the identity vectors. Not the "
                         "model seed -- who a receptor is should not change with the "
                         "training run -- but sweeping it checks that no result rests "
                         "on one lucky set of directions")
    ap.add_argument("--no-mix-renorm", action="store_true",
                    help="--dial nodes: skip the rescaling that holds the mixture's "
                         "centred spread constant. Off, the middle of the dial is "
                         "quieter than both ends by sqrt(a^2+(1-a)^2) and any dip there "
                         "is an artefact of the parameterisation -- which is what this "
                         "flag exists to demonstrate")
    ap.add_argument("--nodes", choices=["esm", "onehot"], default="esm",
                    help="receptor NODE features. `onehot` removes ESM from the graph "
                         "entirely, so with the gate on it reaches the receptor vector "
                         "ONLY through the frozen branch at weight (1-alpha) -- the "
                         "decomposition in which alpha is an honest fraction of "
                         "structure. Writes its own metrics_*_onehot.csv")
    ap.add_argument("--seed-graph", action="store_true",
                    help="SEED THE GRAPH'S OWN INITIALISATION from --seeds. Off (the "
                         "default) the weights come from torch's global RNG, which is "
                         "drawn from OS entropy and then advanced by whatever else that "
                         "worker trained first -- which is why the alpha=1 and "
                         "graph_legacy arms, provably the same computation on the same "
                         "input, do not land on the same number. On, that lottery is "
                         "gone (the scatter-add on CUDA is still atomic, so this is not "
                         "bit-determinism). It is OFF by default because turning it on "
                         "changes every number already in results/graph/ -- a run with "
                         "it is a NEW series, not more folds of an old one, and the "
                         "`seeded_graph` column records which kind each row is")
    ap.add_argument("--no-score-train", dest="score_train", action="store_false",
                    help="skip scoring the fitted head on its own train rows. They cost "
                         "one predict and are the only column in which an overfit head "
                         "is visible at all")
    ap.add_argument("--baselines-only", action="store_true",
                    help="only boost_full + naive (no graph, so seconds not hours) -- the "
                         "cheap way to check this sweep reproduces the table of record "
                         "before spending a GPU on the rest")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="seeds for the graph AND the boosting head. Each is run on "
                         "every fold, so the repeats become folds x seeds: folds vary "
                         "WHICH ROWS are held out, seeds vary the model's own draw "
                         "(graph init, bagging, the head's subsample/colsample), and "
                         "only the two together bound the error bar. 42 is the "
                         "ensembler's own default and the seed every reported number "
                         "was produced at, so keep it in the list -- extra seeds add "
                         "to that row rather than replacing it")
    ap.add_argument("--max-parallel", type=int, default=1,
                    help="total concurrent trainings. Ignored when --per-gpu is given")
    ap.add_argument("--per-gpu", type=int, default=None,
                    help="concurrent trainings PER GPU -- the knob to tune. One graph "
                         "training leaves most of a modern card idle, so raise this "
                         "while watching the memory and util rows of the dashboard "
                         "until either stops improving")
    ap.add_argument("--no-dashboard", action="store_true",
                    help="print one line per finished cell instead of the live block, "
                         "and let the workers' own output through")
    ap.add_argument("--gpus", type=int, nargs="+", default=None,
                    help="GPU indices to use. Default: every card nvidia-smi reports. "
                         "Workers are dealt out in proportion to the memory FREE on "
                         "each, so a card someone else is using gets fewer")
    ap.add_argument("--combos", nargs="+", choices=list(GRAPH_COMBOS),
                    default=list(GRAPH_COMBOS),
                    help="which boosting heads to fit on every trained graph. Both by "
                         "default, and at the cost of one head fit each, since they share "
                         "the graph: cls+mol = [z_prot || molecule] (the graph REPLACES "
                         "ESM), cls+prot+mol = [z_prot || raw ESM || molecule] (it ADDS "
                         "to what boost reads). A head missing from a finished directory "
                         "is BACKFILLED onto the graph already there")
    ap.add_argument("--no-reuse-dumps", dest="reuse_dumps", action="store_false",
                    help="backfill a missing head by training the graph again instead of "
                         "fitting it on the cell's dumped receptor cloud. The dump is "
                         "only used after refitting a recorded head on it reproduces the "
                         "recorded number, so this is for when you want no reuse at all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", help="recompute cells already in the CSV")
    args = ap.parse_args()

    args.mol_source = args.mol_sources[0]        # so paths()/out_path() have one
    if args.variant and any(d != "m2or" for d in args.dataset):
        print("NOTE: --variant is being applied to an insect dataset too; its canonical "
              "graph is q0cov and the filename will NOT record the variant there.",
              flush=True)
    # The molecule source is an outer loop rather than a flag on one run: it changes
    # both the boost's molecular half and the graph's molecule nodes, so each value is
    # its own set of files -- and looping here is what lets the whole grid be one
    # resumable command instead of a shell loop that forgets where it stopped.
    todo = [(mol, ds, regime) for mol in args.mol_sources
            for ds in args.dataset for regime in args.regime]

    # Count the whole grid before starting anything, so the progress bar and the ETA
    # are about the RUN and not about whichever file happens to be open. Cheap: it
    # only reads the CSVs already on disk.
    total = 0
    for mol, ds, regime in todo:
        args.mol_source = mol
        args._variant = args.variant or DEFAULT_VARIANT[ds]
        m, _, rec = sibling_paths(ds, regime, args)
        prev, done = load_done(rec, m, args)
        total += n_heads(plan(repeats(ds, regime, args), args, done,
                              known_cells(prev)))

    gpus = args.gpus or visible_gpus() or [0]
    n_workers = workers_wanted(args, gpus)
    dash = None
    if not args.no_dashboard and total:
        dash = Dashboard(total, gpus if gpus != [0] or visible_gpus() else [],
                         title=f"v8 alpha grid -- {total} heads, {n_workers} workers "
                               f"over {len(gpus)} gpu(s)")
    print(f"\n{total} heads to fit, {n_workers} concurrent "
          f"({'--per-gpu ' + str(args.per_gpu) if args.per_gpu else '--max-parallel ' + str(args.max_parallel)})"
          f" on gpu(s) {gpus}", flush=True)

    written = []
    for i, (mol, ds, regime) in enumerate(todo, 1):
        args.mol_source = mol
        out = sweep(ds, regime, args, dash=dash)
        written.append(out)
        if dash is not None:
            dash.note(f"[{i}/{len(todo)}] finished {out.name}")
    if dash is not None:
        dash.close()
    print("\nwrote:")
    for w in written:
        print(f"  {w}")
    print("\nread with:\n"
          "  python scripts/analysis/headline_table.py    # the numbers, every run\n"
          "  python scripts/analysis/alpha_grid.py        # the dial: geometry + prediction\n"
          "  notebooks/graph/alpha_gate/alpha_gate.ipynb   # the same, as figures")


if __name__ == "__main__":
    main()
