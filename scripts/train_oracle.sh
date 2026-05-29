#!/usr/bin/env bash
set -e

GPU=0
SEED=36
DATASET_NAME="imagenet"   # 학습은 imagenet train split
TRAIN_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"
BASE_OUT="output/stage2_results/oracle_route/${DATASET_NAME}/seed${SEED}"

# K 스윕(2~5). 이미 gen_oracle_labels.sh로 오라클 만들어놨다고 가정
for K in 4 5; do
  OUTDIR="${BASE_OUT}/K${K}"
  echo "== TRAIN K=${K} -> ${OUTDIR}"
  CUDA_VISIBLE_DEVICES=${GPU} python trainers/stage2_train_eval_oracle.py \
    --train --eval_only  \
    --stage1_output_dir "${TRAIN_DIR}" \
    --output_dir "${OUTDIR}" \
    --seed ${SEED} \
    --dataset_name "${DATASET_NAME}" \
    --epochs 5 \
    --lr 5e-1 \
    --batch_size 512 \
    --loss_type CE \
    --lambda_route_kl 1.0 \
    --selection_mode topk \
    --top_k ${K} \
    --oracle_k ${K} \
    --scheduler step
done

echo "Training done."
