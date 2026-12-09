#!/bin/bash
# Fast lane, GPU 1: ProSmith -> MolOR -> Hladis on HDBSCAN 42-46.
set -u
R=/home/jovyan/shares/SR004.nfs2/gulii/Olfaction-Binding
cd "$R"
OUT=results/baselines/m2or-hdbscan
UV=/home/jovyan/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11
PROT=data/embeddings/proteins/esm3_m2or.npz
MOL=data/embeddings/molecules/chemberta_77m_m2or.npz
RES=data/embeddings/proteins/esm3_per_residue_m2or.npz
export CUDA_VISIBLE_DEVICES=1
export ORBIND_BOOST_DEVICE=cuda

run_one () {
  local name="$1" py="$2" cls="$3" prefix="${4:-}"
  echo "=== ${name} ==="
  ${prefix} "$py" scripts/modeling/train/train_ensemble_boost.py \
    --regime full_full --full-full-mode cluster_hdbscan \
    --repeats 42 43 44 45 46 \
    --out-dir "$OUT" --run-name "$name" \
    --source "cls=$cls" \
    --source "prot=esm:$PROT:esm3-sm-open-v1" \
    --source "mol=gin:$MOL:chemberta_77m" \
    --combos "1 123" --on-missing drop \
    --max-parallel 1 --gpus 0
  echo "=== ${name} rc=$? ==="
}

run_one hdbscan_prosmith_esm3 .venv-controls/bin/python \
  "prosmith:$RES:::data/external/ofm/saved_model/pretraining_IC50_6gpus_bs144_1.5e-05_layers6.txt.pkl"
run_one hdbscan_molor_esm3 .venv-molor/bin/python "molor:$RES"
PYTHONPATH="$R/.venv/lib/python3.11/site-packages" \
  run_one hdbscan_hladis_esm3 "$UV" "hladis:$PROT"
echo "FAST_LANE_DONE"
