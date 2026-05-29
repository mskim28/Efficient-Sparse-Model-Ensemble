# FILE: visualize_weights.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import argparse
from collections import OrderedDict

# 이 모델 리스트는 stage2_train_eval.py의 MODELS_TO_USE와 반드시 일치해야 합니다.
MODELS_TO_USE = OrderedDict({
    "RN50":      {"type": "clip", "id": "RN50"},
    "RN101":     {"type": "clip", "id": "RN101"},
    "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
    "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"},
    "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
})

def visualize_tsne(weights_path, output_dir):
    """
    저장된 가중치 텐서를 로드하여 t-SNE로 시각화하고,
    가장 높은 가중치를 받은 모델을 기준으로 색상을 지정합니다.
    """
    print(f"Loading weights from: {weights_path}")
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at {weights_path}")
        return

    # 1. 데이터 로드 및 준비
    weights = torch.load(weights_path, map_location='cpu').numpy()
    model_names = list(MODELS_TO_USE.keys())
    num_samples, num_models = weights.shape
    
    # 각 샘플에서 가장 높은 가중치를 가진 모델의 인덱스 찾기
    dominant_model_indices = np.argmax(weights, axis=1)

    print(f"Loaded {num_samples} samples.")
    print("Running t-SNE... (This may take a moment)")

    # 2. t-SNE 실행
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    tsne_results = tsne.fit_transform(weights)

    print("t-SNE finished. Generating plot...")

    # 3. 시각화
    plt.figure(figsize=(14, 10))
    
    # 색상 맵 정의
    colors = plt.cm.get_cmap('tab10', num_models)

    # 각 모델별로 다른 색상/마커로 플롯
    for i in range(num_models):
        # 현재 모델(i)이 지배적인 샘플들의 인덱스를 찾기
        indices = np.where(dominant_model_indices == i)
        
        # 해당 샘플들의 t-SNE 좌표를 플롯
        plt.scatter(
            tsne_results[indices, 0], 
            tsne_results[indices, 1], 
            color=colors(i),
            label=f"{model_names[i]} ({len(indices[0])} samples)", # 범례에 샘플 수도 표시
            alpha=0.7,
            s=50 # 점 크기
        )

    plt.title(f't-SNE Visualization of Gating Weights', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(title='Dominant Model', bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # 결과 저장
    os.makedirs(output_dir, exist_ok=True)
    dataset_name = os.path.basename(weights_path).split('_weights_')[0]
    save_path = os.path.join(output_dir, f'tsne_weights_{dataset_name}.png')
    
    plt.tight_layout(rect=[0, 0, 0.85, 1]) # 범례가 잘리지 않도록 레이아웃 조정
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize gating weights using t-SNE.")
    parser.add_argument('--weights_path', type=str, required=True, help="Path to the saved weights .pt file.")
    parser.add_argument('--output_dir', type=str, default='./output/visualizations', help="Directory to save the plot.")
    args = parser.parse_args()
    
    visualize_tsne(args.weights_path, args.output_dir)