#!/bin/bash
set -e
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
export PYTHONPATH="$R/.venv/lib/python3.11/site-packages"
UV=/home/jovyan/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11
export ORBIND_BOOST_DEVICE=cpu
export CUDA_VISIBLE_DEVICES=0
echo "HDBSCAN2: additional 5 splits (47-51), 5 model seeds, per-gpu 4, heads CPU"
"$UV" scripts/modeling/train/run_alpha_gate_sweep.py \
  --dataset m2or --regime hdbscan2 --gpus 0 --per-gpu 4 \
  --alphas 1.0 --seeds 42 43 44 45 46 --folds 47 48 49 50 51 --seed-graph \
  --mol-source chemberta \
  --prot-embeddings 'data/embeddings/proteins/esm3_{ds}.npz' \
  --out results/rebuttal/graph/hdbscan2 --no-dashboard
echo "HDBSCAN2_DONE"
