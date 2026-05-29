#!/usr/bin/env bash
set -e
GPU=0
SEED=36
BASE_OUT="output/stage2_results/oracle_route/imagenet/seed${SEED}"

TEST_DATASETS=(imagenet imagenet_a imagenet_r imagenetv2 imagenet_sketch
               caltech101 dtd eurosat fgvc_aircraft food101
               oxford_flowers oxford_pets stanford_cars ucf101)

for K in 4 5; do
  CKPT="${BASE_OUT}/K${K}/stage2_student_model_seed${SEED}.pt"
  if [ ! -f "$CKPT" ]; then
    echo "✗ checkpoint not found: $CKPT"; exit 1
  fi
  for DATA in "${TEST_DATASETS[@]}"; do
    STAGE1_TEST_DIR="output/evaluation/TuneEn/En_ep5_batch128_16shots/${DATA}/seed${SEED}"
    OUTDIR="${BASE_OUT}/K${K}/eval_${DATA}"
    mkdir -p "$OUTDIR"
    echo "== EVAL K=${K} on ${DATA} -> ${OUTDIR}"
    CUDA_VISIBLE_DEVICES=${GPU} python trainers/stage2_train_eval_oracle.py \
      --eval_only \
      --ckpt_path "${CKPT}" \
      --stage1_output_dir "${STAGE1_TEST_DIR}" \
      --output_dir "${OUTDIR}" \
      --seed ${SEED} \
      --dataset_name "${DATA}" \
      --selection_mode topk \
      --top_k ${K}
  done
done
