#!/bin/bash
# E5 3-layer graph on v5 cold, two GPUs, XGBoost heads on the same GPU.
# Usage: bash run_e5_layers_v5_2gpu.sh 3
# Smoke: FOLDS=42 SEEDS="42 43" OUT=/tmp/e5_smoke bash run_e5_layers_v5_2gpu.sh 3
set -e
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
export PYTHONPATH="$R/.venv/lib/python3.11/site-packages"
UV=/home/jovyan/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11
export ORBIND_BOOST_DEVICE=cuda
L=${1:-3}
case "$L" in
  3) FAN="25 10 10" ;;
  4) FAN="25 10 10 10" ;;
  *) FAN="25 10" ;;
esac
FOLDS=${FOLDS:-"42 43 44 45 46"}
SEEDS=${SEEDS:-"42 43 44 45 46"}
OUT=${OUT:-"results/rebuttal/layers/L${L}"}
echo "E5: ${L} layers, folds ${FOLDS}, seeds ${SEEDS}, GPUs 0 1, per-gpu 1, boost cuda"
"$UV" scripts/modeling/train/run_alpha_gate_sweep.py \
  --dataset m2or --regime inductive --layers "$L" --fanout $FAN \
  --gpus 0 1 --per-gpu 1 \
  --alphas 1.0 --seeds $SEEDS --folds $FOLDS --seed-graph \
  --mol-source chemberta \
  --prot-embeddings 'data/embeddings/proteins/esm3_{ds}.npz' \
  --out "$OUT" --no-dashboard
echo "E5_L${L}_DONE"
