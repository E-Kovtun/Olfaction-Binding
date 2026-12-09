#!/bin/bash
set -e
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
export PYTHONPATH="$R/.venv/lib/python3.11/site-packages"
export ORBIND_BOOST_DEVICE=cpu
export CUDA_VISIBLE_DEVICES=0
echo "profile on butina60: response_only and response_only+ESM, 5 splits x 5 seeds"
.venv-molor/bin/python scripts/modeling/analysis/profile_baseline.py \
  --dataset m2or --regime butina60 \
  --variants profile_all_nomask profile_all_nomask_esm \
  --out results/rebuttal/profile
echo "PROFILE_BUTINA60_DONE"
