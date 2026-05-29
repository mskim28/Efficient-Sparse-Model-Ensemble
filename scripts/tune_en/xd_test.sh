#!/bin/bash
# /home/minseo0228/PROJECT/Ensemble_VLM/scripts/tune_en/xd_test.sh
# custom config
DATA="/home/minseo0228/PROJECT/DATA"
TRAINER=TuneEn

DATASET=$1
SEED=$2
GPU=$3

CFG=En_ep5_batch128
SHOTS=16
LOADEP=5


DIR=output_final4/evaluation/${TRAINER}/${CFG}_${SHOTS}shots/${DATASET}/seed${SEED}
if [ -d "$DIR" ]; then
    echo "Results are available in ${DIR}. Skip this job"
else
    echo "Run this job and save the output to ${DIR}"

    CUDA_VISIBLE_DEVICES=${GPU} python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    --model-dir output_final4/imagenet/${TRAINER}/${CFG}_${SHOTS}shots/seed${SEED} \
    --load-epoch ${LOADEP} \
    --eval-only
fi