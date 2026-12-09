#!/bin/bash
# E5: depth ablation on the v5 cold split. Usage: bash run_e5_layers_v5.sh 3
set -e
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
export PYTHONPATH="$R/.venv/lib/python3.11/site-packages"
UV=/home/jovyan/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11
export ORBIND_BOOST_DEVICE=cpu
export CUDA_VISIBLE_DEVICES=0
L=${1:-3}
case "$L" in
  3) FAN="25 10 10" ;;
  4) FAN="25 10 10 10" ;;
  *) FAN="25 10" ;;
esac
echo "E5: ${L} layers on v5 cold, 5 splits x 5 seeds, per-gpu 2, heads on CPU"
"$UV" scripts/modeling/train/run_alpha_gate_sweep.py \
  --dataset m2or --regime inductive --layers "$L" --fanout $FAN \
  --gpus 0 --per-gpu 2 \
  --alphas 1.0 --seeds 42 43 44 45 46 --folds 42 43 44 45 46 --seed-graph \
  --mol-source chemberta \
  --prot-embeddings 'data/embeddings/proteins/esm3_{ds}.npz' \
  --out "results/rebuttal/layers/L${L}" --no-dashboard
echo "E5_L${L}_DONE"
