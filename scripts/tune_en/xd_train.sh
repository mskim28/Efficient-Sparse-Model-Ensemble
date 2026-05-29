# /home/minseo0228/PROJECT/Ensemble_VLM/scripts/tune_en/xd_train.sh

#!/bin/bash
# custom config
DATA="/home/minseo0228/PROJECT/DATA"
TRAINER=TuneEn #TuneEnFromFeatures

DATASET=$1
SEED=$2
GPU=$3

CFG=En_ep5_batch128
SHOTS=16


# DIR=output/${DATASET}/${TRAINER}/${CFG}_${SHOTS}shots/seed${SEED}
DIR=output_final4/${DATASET}/TuneEn/${CFG}_${SHOTS}shots/seed${SEED}

if [ -d "$DIR" ]; then
    echo "Results are available in ${DIR}."
else
    echo "Run this job and save the output to ${DIR}"

    CUDA_VISIBLE_DEVICES=${GPU} python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    DATASET.NUM_SHOTS ${SHOTS}
fi