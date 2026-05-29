#!/usr/bin/env bash
set -e

GPU=0
SEED=36
DATASET_NAME="ImageNet"
STAGE1_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"
BASE_OUT="output/stage2_results/oracle_route/${DATASET_NAME}/seed${SEED}"

for K in 2 3 4 5; do
  OUTDIR="${BASE_OUT}/K${K}"
  echo "== Train/Eval with K=${K} -> ${OUTDIR}"
  CUDA_VISIBLE_DEVICES=${GPU} python trainers/stage2_train_eval_oracle.py \
    --train \
    --stage1_output_dir "${STAGE1_DIR}" \
    --output_dir "${OUTDIR}" \
    --seed ${SEED} \
    --dataset_name ${DATASET_NAME} \
    --epochs 40 \
    --lr 5e-5 \
    --batch_size 512 \
    --loss_type CE \
    --lambda_route_kl 1.0 \
    --selection_mode topk \
    --top_k ${K} \
    --oracle_k ${K} \
    --scheduler step
done

echo "All done."
