#!/bin/bash

# ==========================================================
# End-to-End Model Evaluation Script
# ==========================================================

# --- [사용자 설정 필요] ---
# 1. 이전에 학습시킨 End-to-End 모델의 경로를 지정하세요.
TRAINED_MODEL_PATH="/home/minseo0228/PROJECT/Ensemble_VLM/output/my_end_to_end_run_1/end_to_end_model_seed32_final.pt" 

# 2. 테스트 데이터셋의 루트 디렉토리
DATA_ROOT_DIR="/home/minseo0228/PROJECT/DATA"

# 3. 전문가(Expert) 모델들의 테스트 로짓이 저장된 기본 디렉토리
PRECOMPUTED_LOGITS_DIR="/home/minseo0228/PROJECT/PreComputedData/precomputed_test_data"
# -------------------------

# 평가 스크립트 파일명
EVAL_SCRIPT="evaluate_end_to_end.py"

# 학습 시 사용했던 모델 키 (일관성 유지를 위해 필요)
STAGE1_MODEL_KEYS=("RN50" "RN101" "ViT-B-16" "ViT-B-32" "ViT-L-14" "SigLIP-B")

# 평가할 테스트 데이터셋 목록
TEST_DATASETS=(
    "ImageNetA"
    "ImageNetR"
    "ImageNetV2"
    "ImageNetSketch"
    "Caltech101"
    "DescribableTextures" # DTD
    "EuroSAT"
    "FGVCAircraft"
    "Food101"
    "OxfordFlowers"
    "OxfordPets"
    "StanfordCars"
    "UCF101"
)

# 종합 로그 파일 설정
MODEL_DIR=$(dirname "$TRAINED_MODEL_PATH")
SUMMARY_LOG_FILE="$MODEL_DIR/evaluation_summary_$(basename $TRAINED_MODEL_PATH .pt).log"

# 모델 존재 여부 확인
if [ ! -f "$TRAINED_MODEL_PATH" ]; then
    echo "ERROR: Trained model not found at $TRAINED_MODEL_PATH"
    exit 1
fi

echo "===================================================" | tee "$SUMMARY_LOG_FILE"
echo "Starting Evaluation for model: $TRAINED_MODEL_PATH" | tee -a "$SUMMARY_LOG_FILE"
echo "Evaluation log will be saved to: $SUMMARY_LOG_FILE"
echo "===================================================" | tee -a "$SUMMARY_LOG_FILE"

# 모든 테스트 데이터셋에 대해 평가 실행
for DATASET in "${TEST_DATASETS[@]}"; do
    echo -e "\n--- Evaluating on dataset: $DATASET ---"
    
    python "$EVAL_SCRIPT" \
        --model_checkpoint_path "$TRAINED_MODEL_PATH" \
        --dataset_name "$DATASET" \
        --data_root "$DATA_ROOT_DIR" \
        --precomputed_test_data_base_dir "$PRECOMPUTED_LOGITS_DIR" \
        --stage1_original_model_keys "${STAGE1_MODEL_KEYS[@]}" \
        2>&1 | tee -a "$SUMMARY_LOG_FILE" # 개별 로그 파일과 종합 로그 파일에 모두 출력

    echo "----------------------------------------"
done

echo -e "\nAll evaluations completed." | tee -a "$SUMMARY_LOG_FILE"
echo "Summary available in: $SUMMARY_LOG_FILE"