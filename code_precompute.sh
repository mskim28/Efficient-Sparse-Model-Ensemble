# 예시: 4개의 기본 모델에 대해 16-shot, seed 1로 사전 계산 수행
python precompute.py \
    --output-dir "/home/minseo0228/PROJECT/PreComputedData/new/precomputed_16shot_seed1" \
    --data-root "/home/minseo0228/PROJECT/DATA" \
    --model-pool "RN50" "RN101" "ViT-B-16" "ViT-B-32" "ViT-L-14" "SigLIP-B" "SigLIP-L" "SigLIP-SO"\
    --num-shots 16 \
    --seed 1 \
    --batch-size 256 \
    --device "cuda:0"