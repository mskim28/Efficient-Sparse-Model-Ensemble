#!/usr/bin/env bash
set -e

SEED=36
STAGE1_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"
# 예: 특정 후보만 쓰고 싶으면 아래처럼: WHITELIST="ViT-L-14,RN50x4-openai"
WHITELIST=""

echo "==== Oracle label generation (train split, K=2..5) ===="
for K in 2 3 4 5; do
  python tools/make_oracle_labels.py \
    --stage1_output_dir "${STAGE1_DIR}" \
    --seed ${SEED} \
    --split train \
    --k ${K} \
    --whitelist "${WHITELIST}"
done

echo "Done."
