#!/bin/bash
# Queued behind the E5 L3 run: clean v5 profile table, only the three
# ESM+molecule variants (mask-only, response-only, ternary S_508).
set -e
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
while ps -p 795853 >/dev/null 2>&1; do sleep 20; done
cd "$R"
export PYTHONPATH="$R/.venv/lib/python3.11/site-packages"
export ORBIND_BOOST_DEVICE=cpu
export CUDA_VISIBLE_DEVICES=
.venv-molor/bin/python scripts/modeling/analysis/profile_baseline.py \
  --dataset m2or --regime cold \
  --variants profile_all_maskonly_esm profile_all_nomask_esm profile_all_ternary_esm \
  --out results/rebuttal/profile_v5_clean
echo "PROFILE_V5_CLEAN_DONE"
