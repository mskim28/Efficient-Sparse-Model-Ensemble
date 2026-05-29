# #!/bin/bash

# GPU=0
# SEED=32

# DATASET_NAME="ImageNet"


# STAGE1_TRAIN_DATA_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"

# OUTPUT_DIR="output/stage2_results/${DATASET_NAME}/seed${SEED}"


# echo "=========================================================="
# echo "▶️  Starting Stage 2 Training on: ${DATASET_NAME}"
# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 5 \
#     --lr 1e-4 \
#     --batch_size 32 \
#     --lambda_kl 0.0 \
#     --lambda_ce 1.0 \
#     --confidence_threshold 0.07

# echo " Training finished. The model is saved in ${OUTPUT_DIR}"

#!/bin/bash

# GPU=0
# SEED=32

# DATASET_NAME="ImageNet"


# STAGE1_TRAIN_DATA_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"

# OUTPUT_DIR="output/stage2_results/${DATASET_NAME}/seed${SEED}"


# echo "=========================================================="
# echo "▶️  Starting Stage 2 Training on: ${DATASET_NAME}"
# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 5 \
#     --lr 1e-4 \
#     --batch_size 512 \
#     --lambda_ce 1.0 \
#     --confidence_threshold 0.05 \
#     --lambda_load 0.00 \
#     --lambda_sparsity 0.00 \

# echo " Training finished. The model is saved in ${OUTPUT_DIR}"


# !/bin/bash

# GPU=0
# SEED=32

# DATASET_NAME="ImageNet"

# STAGE1_TRAIN_DATA_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"
# OUTPUT_DIR="output/stage2_results/${DATASET_NAME}/seed${SEED}"

# echo "=========================================================="
# echo "▶️  Starting Stage 2 Training on: ${DATASET_NAME}"
# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 1 \
#     --lr 5e-5 \
#     --batch_size 512 \
#     --confidence_threshold 0.02 \
#     --loss_type CE


# !/bin/bash
### 주석처리 8/14 ## 
# GPU=0
# SEED=36
# DATASET_NAME="ImageNet"
# STAGE1_TRAIN_DATA_DIR="output5/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"

# # --- Option 1: Train using Top-K selection ---
# SELECTION_MODE="topk"  #topk confidence
# TOP_K=5 # Select top 3 models
# # OUTPUT_DIR="output_1/stage2_results/expand_models/${DATASET_NAME}/${SELECTION_MODE}_k${TOP_K}/seed${SEED}"
# OUTPUT_DIR="output5/stage2_results/expand_models/${DATASET_NAME}/${SELECTION_MODE}_top5_v2/seed${SEED}"


# echo "=========================================================="
# # echo " Starting Stage 2 Training (Mode: ${SELECTION_MODE}, K=${TOP_K}) on: ${DATASET_NAME}"
# echo " Starting Stage 2 Training (Mode: ${SELECTION_MODE}) on: ${DATASET_NAME}"

# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 1 \
#     --lr 5e-5\
#     --batch_size 512 \
#     --loss_type CE \
#     --selection_mode "${SELECTION_MODE}" \
#     --top_k ${TOP_K} \
#     --scheduler cosine \
#     --confidence_threshold 0.03
# ## 주석 처리 8/14 ## 

# --- Option 2: Train using Confidence Threshold (Original Method) ---
# SELECTION_MODE="confidence"
# CONF_THRESHOLD=0.01
# OUTPUT_DIR="output/stage2_results/${DATASET_NAME}/${SELECTION_MODE}_thresh${CONF_THRESHOLD}/seed${SEED}"

# echo "=========================================================="
# echo "▶️  Starting Stage 2 Training (Mode: ${SELECTION_MODE}, Thresh=${CONF_THRESHOLD}) on: ${DATASET_NAME}"
# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 1 \
#     --lr 5e-5 \
#     --batch_size 512 \
#     --loss_type CE \
#     --selection_mode "${SELECTION_MODE}" \
#     --confidence_threshold ${CONF_THRESHOLD}


# GPU=0
# SEED=36
# DATASET_NAME="ImageNet"
# STAGE1_TRAIN_DATA_DIR="output5/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"

# # --- Option 1: Train using Top-K selection ---
# SELECTION_MODE="topk"  #topk confidence
# TOP_K=5 # Select top 5 models
# # OUTPUT_DIR="output_1/stage2_results/expand_models/${DATASET_NAME}/${SELECTION_MODE}_k${TOP_K}/seed${SEED}"
# OUTPUT_DIR="output5/stage2_results/expand_models/${DATASET_NAME}/${SELECTION_MODE}_top5_v2/seed${SEED}"


# echo "=========================================================="
# echo " Starting Stage 2 Training (Mode: ${SELECTION_MODE}, K=${TOP_K}) on: ${DATASET_NAME}"
# echo " Using Knowledge Distillation (KL-Div Loss)" # <-- 로그 추가 (선택 사항)
# echo "=========================================================="
# echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
# echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
# echo ""

# CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#     --train \
#     --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
#     --output_dir "${OUTPUT_DIR}" \
#     --seed ${SEED} \
#     --dataset_name ${DATASET_NAME} \
#     --epochs 3 \
#     --lr 5e-5 \
#     --batch_size 512 \
#     --loss_type CE_KD_LOAD \
#     --lambda_kd 0.2\
#     --selection_mode "${SELECTION_MODE}" \
#     --top_k ${TOP_K} \
#     --scheduler cosine \
#     --confidence_threshold 0.03

#!/bin/bash

GPU=0
SEED=36
DATASET_NAME="ImageNet"
STAGE1_TRAIN_DATA_DIR="output/imagenet/TuneEn/En_ep5_batch128_16shots/seed${SEED}"

SELECTION_MODE="topk"
TOP_K=10
OUTPUT_DIR="output/stage2_results/expand_models_1029_v2_bce001_v2/${DATASET_NAME}/${SELECTION_MODE}/seed${SEED}"

echo "=========================================================="
echo " Starting Stage 2 Training (Mode: ${SELECTION_MODE}, K=${TOP_K}) on: ${DATASET_NAME}"
echo " Using Knowledge Distillation, Warmup, and Learnable Temperatures" 
echo "=========================================================="
echo "Stage 1 Train Data: ${STAGE1_TRAIN_DATA_DIR}"
echo "Trained Stage 2 Model will be saved to: ${OUTPUT_DIR}"
echo ""

CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
    --train \
    --stage1_output_dir "${STAGE1_TRAIN_DATA_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --seed ${SEED} \
    --dataset_name ${DATASET_NAME} \
    --epochs 5 \
    --lr 5e-1 \
    --batch_size 512 \
    --loss_type CE \
    --selection_mode "${SELECTION_MODE}" \
    --top_k ${TOP_K} \
    --scheduler step \
    --lambda_bce_selection 0.01 # ⭐️<-- 이 부분을 추가해야 합니다. (값은 조절 필요)
    # --warmup_epochs 1
    # --temp_grad_amp_factor 1000.0

    # --learnable_logit \
    # --lambda_kd 0.2\

#    --confidence_threshold 0.03 