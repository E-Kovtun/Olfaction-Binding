#!/bin/bash
# Long lane, GPU 0: LORAX alone on HDBSCAN 42-46, with the NumPy collate patch.
set -u
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
OUT=results/baselines/m2or-hdbscan
PROT=data/embeddings/proteins/esm3_m2or.npz
MOL=data/embeddings/molecules/chemberta_77m_m2or.npz
RES=data/embeddings/proteins/esm3_per_residue_m2or.npz
export CUDA_VISIBLE_DEVICES=0
export ORBIND_BOOST_DEVICE=cuda

echo "=== hdbscan_lorax_esm3_fixed ==="
.venv-controls/bin/python scripts/modeling/train/train_ensemble_boost.py \
  --regime full_full --full-full-mode cluster_hdbscan \
  --repeats 42 43 44 45 46 \
  --out-dir "$OUT" --run-name hdbscan_lorax_esm3_fixed \
  --source "cls=lorax:$RES" \
  --source "prot=esm:$PROT:esm3-sm-open-v1" \
  --source "mol=gin:$MOL:chemberta_77m" \
  --combos "1 123" --on-missing drop \
  --max-parallel 1 --gpus 0
echo "=== hdbscan_lorax_esm3_fixed rc=$? ==="
echo "LORAX_LANE_DONE"
