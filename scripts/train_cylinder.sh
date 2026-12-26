#!/bin/bash
# Fig. 4a (cylinder, in-distribution): one seed of the authors' staged training.
# Usage: bash scripts/train_cylinder.sh [seed]
#   Short check:  STAGE1_EPOCHS=101 STAGE3_EPOCHS=301 CKPT_EVERY=100 bash scripts/train_cylinder.sh 0
#   Full run:     bash scripts/train_cylinder.sh 0      (101 + 3001 epochs, checkpoint every 250)
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}   # one GPU: the model pins its tensors to a single device
export MODEL_SEED=${1:-0}
export ICSSL_ROOT=${ICSSL_ROOT:-$PWD/runs/cylinder_t1.5_seed$MODEL_SEED}
mkdir -p "$ICSSL_ROOT"
# arguments: manifolds, target ratio, label threshold, test manifold, config id, id/ood, noise, factor, dataset size
# config id 7 = 2-layer ICL head, RBF kernel, feed-forward layers
bash external/ICL_Semi/script/run_image.sh cylinder None 1.5 cylinder 7 id 0 0 5000 2>&1 | tee "$ICSSL_ROOT/train.log"
