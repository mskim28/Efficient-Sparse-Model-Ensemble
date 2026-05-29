# #!/bin/bash

# GPU=0
# SEED=32

# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/seed${SEED}"

# # 테스트할 데이터셋 목록 
# TEST_DATASETS=(
#     "imagenet"
#     "caltech101"
#     "dtd"
#     "eurosat"
#     "fgvc_aircraft"
#     "food101"
#     "oxford_flowers"
#     "oxford_pets"
#     "stanford_cars"
#     "ucf101"
# )


# echo "Starting evaluation run for all specified datasets..."
# echo "Using trained Stage 2 model from: ${STAGE2_MODEL_DIR}"

# for DATASET in "${TEST_DATASETS[@]}"
# do
#     echo ""
#     echo "=========================================================="
#     echo "  Testing on: ${DATASET}"
#     echo "=========================================================="


#     # (Stage 1의 xd_test.sh 스크립트의 출력 경로 구조를 따름)
#     STAGE1_TEST_DATA_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/evaluation/TuneEn/En_ep5_batch128_16shots/${DATASET}/seed${SEED}"

#     CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#         --eval_only \
#         --stage1_output_dir "${STAGE1_TEST_DATA_DIR}" \
#         --output_dir "${STAGE2_MODEL_DIR}" \
#         --seed ${SEED} \
#         --dataset_name ${DATASET} \
#         --batch_size 16
# done

# echo ""
# echo "All tests finished."


#!/bin/bash

# GPU=0
# SEED=32

# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/seed${SEED}"

# # 테스트할 데이터셋 목록 
# TEST_DATASETS=(
#     "imagenet"
#     "caltech101"
#     "dtd"
#     "eurosat"
#     "fgvc_aircraft"
#     "food101"
#     "oxford_flowers"
#     "oxford_pets"
#     "stanford_cars"
#     "ucf101"
# )

# # [수정] 스크립트 시작 시, 이전 '테스트' 관련 로그 및 요약 파일 삭제
# SUMMARY_FILE="${STAGE2_MODEL_DIR}/temp_accuracy_summary_seed${SEED}.txt"
# TEST_WEIGHTS_FILE="${STAGE2_MODEL_DIR}/stage2_test_weights_seed${SEED}.txt"
# rm -f "${SUMMARY_FILE}"
# # rm -f "${TEST_WEIGHTS_FILE}"

# echo "Starting evaluation run for all specified datasets..."
# echo "Using trained Stage 2 model from: ${STAGE2_MODEL_DIR}"

# for DATASET in "${TEST_DATASETS[@]}"
# do
#     echo ""
#     echo "=========================================================="
#     echo "  Testing on: ${DATASET}"
#     echo "=========================================================="


#     # (Stage 1의 xd_test.sh 스크립트의 출력 경로 구조를 따름)
#     STAGE1_TEST_DATA_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/evaluation/TuneEn/En_ep5_batch128_16shots/${DATASET}/seed${SEED}"

#     CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#         --eval_only \
#         --stage1_output_dir "${STAGE1_TEST_DATA_DIR}" \
#         --output_dir "${STAGE2_MODEL_DIR}" \
#         --seed ${SEED} \
#         --dataset_name ${DATASET} \
#         --batch_size 32 
# done

# echo ""
# echo "All tests finished."

#!/bin/bash


# ### 주석처리 ## 다시 주석처리 ##
# GPU=0
# SEED=36

# # --- Configure which trained model to use for evaluation ---
# # Option 1: Evaluate a model trained with Top-K
# SELECTION_MODE="topk"
# TOP_K=6
# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output5/stage2_results/expand_models/ImageNet/${SELECTION_MODE}_top6/seed${SEED}"
# EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --top_k ${TOP_K}"

# # Option 2: Evaluate a model trained with Confidence Threshold
# # SELECTION_MODE="confidence"
# # CONF_THRESHOLD=0.01
# # STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/${SELECTION_MODE}_thresh${CONF_THRESHOLD}/seed${SEED}"
# # EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --confidence_threshold ${CONF_THRESHOLD}"

# # --- Test datasets ---
# TEST_DATASETS=(
#     "imagenet" "imagenet_a" "imagenet_r" "iamgenetv2" "imagenet_sketch"
#     "caltech101" "dtd" "eurosat" "fgvc_aircraft"
#     "food101" "oxford_flowers" "oxford_pets" "stanford_cars" "ucf101"
# )

# # Clean up previous logs if they exist
# SUMMARY_FILE="${STAGE2_MODEL_DIR}/temp_accuracy_summary_seed${SEED}.txt"
# # rm -f "${SUMMARY_FILE}"

# echo "Starting evaluation run for all specified datasets..."
# echo "Using trained Stage 2 model from: ${STAGE2_MODEL_DIR}"
# echo "Evaluation parameters: ${EVAL_PARAMS}"

# for DATASET in "${TEST_DATASETS[@]}"
# do
#     echo ""
#     echo "=========================================================="
#     echo "  Testing on: ${DATASET}"
#     echo "=========================================================="

#     STAGE1_TEST_DATA_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output5/evaluation/TuneEn/En_ep5_batch128_16shots/${DATASET}/seed${SEED}"

#     CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#         --eval_only \
#         --stage1_output_dir "${STAGE1_TEST_DATA_DIR}" \
#         --output_dir "${STAGE2_MODEL_DIR}" \
#         --seed ${SEED} \
#         --dataset_name ${DATASET} \
#         --batch_size 512 \
#         ${EVAL_PARAMS} # Pass the selection mode parameters
# done

# echo ""
# echo "All tests finished." ## 다시 주석 처리 ##

#!/bin/bash

### 주석처리 ##
GPU=0
SEED=36

# --- Configure which trained model to use for evaluation ---
# Option 1: Evaluate a model trained with Top-K
SELECTION_MODE="topk"
TOP_K=10
STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/expand_models_1029_v2_bce001_v2/ImageNet/${SELECTION_MODE}/seed${SEED}"
EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --top_k ${TOP_K}"

# Option 2: Evaluate a model trained with Confidence Threshold
# SELECTION_MODE="confidence"
# CONF_THRESHOLD=0.01
# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/${SELECTION_MODE}_thresh${CONF_THRESHOLD}/seed${SEED}"
# EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --confidence_threshold ${CONF_THRESHOLD}"

# --- Test datasets ---
TEST_DATASETS=(
    "imagenet" 
    "imagenet_a" "imagenet_r" "imagenetv2" "imagenet_sketch"
    "caltech101" 
    "dtd" 
    "eurosat" 
    "fgvc_aircraft"
    "food101" 
    "oxford_flowers" 
    "oxford_pets" 
    "stanford_cars" 
    "ucf101"
)

# 결과를 저장할 요약 파일 경로를 지정합니다.
SUMMARY_FILE="${STAGE2_MODEL_DIR}/temp_accuracy_summary_seed${SEED}1029_v3.txt"
# 스크립트 실행 시 이전 요약 파일이 있다면 삭제하여 항상 새로운 결과를 저장합니다.
rm -f "${SUMMARY_FILE}"

echo "Starting evaluation run for all specified datasets..."
echo "Results will be saved to: ${SUMMARY_FILE}"
echo "Using trained Stage 2 model from: ${STAGE2_MODEL_DIR}"
echo "Evaluation parameters: ${EVAL_PARAMS}"

# 각 데이터셋에 대해 루프를 실행합니다.
for DATASET in "${TEST_DATASETS[@]}"
do
    # 터미널에 현재 어떤 데이터셋을 테스트하는지 표시합니다.
    echo ""
    echo "=========================================================="
    echo "  Testing on: ${DATASET}"
    echo "=========================================================="

    STAGE1_TEST_DATA_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/evaluation/TuneEn/En_ep5_batch128_16shots/${DATASET}/seed${SEED}"

    # ==================================================================
    # 핵심 수정 사항: 파이썬 스크립트의 출력을 SUMMARY_FILE에 추가합니다.
    # 괄호 안의 모든 `echo`와 `python` 명령어의 출력이 `>>`를 통해 파일에 기록됩니다.
    # ==================================================================
    (
        echo "--- Results for ${DATASET} ---"
        CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
            --eval_only \
            --stage1_output_dir "${STAGE1_TEST_DATA_DIR}" \
            --output_dir "${STAGE2_MODEL_DIR}" \
            --seed ${SEED} \
            --dataset_name ${DATASET} \
            --batch_size 512 \
            # --specific_test_file /home/minseo0228/PROJECT/Ensemble_VLM/output_final/evaluation/TuneEn/En_ep5_batch128_16shots/eurosat/seed36/incorrect_predictions_seed36.json \
            ${EVAL_PARAMS}
        echo "" # 결과 사이에 한 줄 띄어쓰기를 추가합니다.
    ) >> "${SUMMARY_FILE}"

done

echo ""
echo "All tests finished."
echo "Final accuracy summary saved to: ${SUMMARY_FILE}"

# 주석처리
#!/bin/bash

# GPU=0
# SEED=32

# --- Configure which trained model to use for evaluation ---
# Option 1: Evaluate a model trained with Top-K (주석 처리)
# SELECTION_MODE="topk"
# TOP_K=2
# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/${SELECTION_MODE}_k${TOP_K}/seed${SEED}"
# EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --top_k ${TOP_K}"

# Option 2: Evaluate a model trained with Confidence Threshold (주석 처리)
# SELECTION_MODE="confidence"
# CONF_THRESHOLD=0.01
# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/${SELECTION_MODE}_thresh${CONF_THRESHOLD}/seed${SEED}"
# EVAL_PARAMS="--selection_mode ${SELECTION_MODE} --confidence_threshold ${CONF_THRESHOLD}"

# Option 3: Evaluate with Average Ensemble (새로 추가된 옵션)
# 이 옵션은 학습된 모델 없이 모든 전문가 모델을 1:1로 평균냅니다.
# STAGE2_MODEL_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/stage2_results/ImageNet/avg_ensemble/seed${SEED}"
# EVAL_PARAMS="--avg_ensemble"


# # --- Test datasets ---
# TEST_DATASETS=(
#     "imagenet"
#     "caltech101" "dtd" "eurosat" "fgvc_aircraft"
#     "food101" "oxford_flowers" "oxford_pets" "stanford_cars" "ucf101"
# )

# # Clean up previous logs if they exist
# SUMMARY_FILE="${STAGE2_MODEL_DIR}/temp_accuracy_summary_seed${SEED}.txt"
# # avg_ensemble 모드를 위해 결과 저장 디렉토리를 미리 생성해줍니다.
# mkdir -p "${STAGE2_MODEL_DIR}"
# rm -f "${SUMMARY_FILE}"

# echo "Starting evaluation run for all specified datasets..."
# echo "Evaluation Mode: Average Ensemble"
# echo "Results will be saved to: ${STAGE2_MODEL_DIR}"
# echo "Evaluation parameters: ${EVAL_PARAMS}"

# for DATASET in "${TEST_DATASETS[@]}"
# do
#     echo ""
#     echo "=========================================================="
#     echo "  Testing on: ${DATASET}"
#     echo "=========================================================="

#     STAGE1_TEST_DATA_DIR="/home/minseo0228/PROJECT/Ensemble_VLM/output/evaluation/TuneEn/En_ep5_batch128_16shots/${DATASET}/seed${SEED}"

#     CUDA_VISIBLE_DEVICES=${GPU} python /home/minseo0228/PROJECT/Ensemble_VLM/trainers/stage2_train_eval.py \
#         --eval_only \
#         --stage1_output_dir "${STAGE1_TEST_DATA_DIR}" \
#         --output_dir "${STAGE2_MODEL_DIR}" \
#         --seed ${SEED} \
#         --dataset_name ${DATASET} \
#         --batch_size 512 \
#         ${EVAL_PARAMS} # --avg_ensemble 플래그가 여기에 전달됩니다.
# done

# echo ""
# echo "All tests finished."