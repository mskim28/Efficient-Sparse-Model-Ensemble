import os
import argparse
import logging
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import pandas as pd
from collections import OrderedDict

# 기존 `evaluator.py`와 동일한 ClassificationEvaluator를 사용합니다.
# 만약 evaluator.py가 없다면, 간단한 버전으로 대체할 수 있습니다.
try:
    from evaluator import ClassificationEvaluator
except ImportError:
    print("Warning: evaluator.py not found. Using a simplified ClassificationEvaluator.")
    class ClassificationEvaluator:
        def __init__(self):
            self.all_preds = []
            self.all_labels = []

        def reset(self):
            self.all_preds = []
            self.all_labels = []

        def process(self, logits, labels):
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            labels = labels.cpu().numpy()
            self.all_preds.extend(preds)
            self.all_labels.extend(labels)

        def evaluate(self):
            from sklearn.metrics import accuracy_score, f1_score
            accuracy = accuracy_score(self.all_labels, self.all_preds)
            f1 = f1_score(self.all_labels, self.all_preds, average='weighted')
            logging.info(f"--- Evaluation Results ---")
            logging.info(f"Accuracy: {accuracy:.4f}")
            logging.info(f"F1 Score (weighted): {f1:.4f}")
            return accuracy, f1

# 이 스크립트에서 사용할 모델 목록을 정의합니다.
# Stage 1에서 이 모델들의 로짓을 생성했을 때와 동일해야 합니다.
MODELS_TO_USE = OrderedDict({
    # "RN50":      {"type": "clip", "id": "RN50"},
    # "RN101":     {"type": "clip", "id": "RN101"},
    # "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
    # "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"},
    "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
})

class SimpleEnsembleDataset(Dataset):
    def __init__(self, stage1_output_dir, seed, split='test'):
        self.split = split
        
        # 레퍼런스 파일에서 이미지 경로와 레이블만 불러옵니다.
        # 이 시나리오에서는 실제 이미지가 필요 없으므로 이미지 로딩 로직은 생략할 수 있습니다.
        # 하지만 기존 데이터셋 구조를 유지하기 위해 로드합니다.
        ref_file = f"{split}_set_RN50_seed{seed}.pt"
        ref_path = os.path.join(stage1_output_dir, ref_file)
        if not os.path.exists(ref_path):
            raise FileNotFoundError(f"Reference data file not found at: {ref_path}")
        
        logging.info(f"Loading image paths and labels from: {ref_path}")
        ref_data = torch.load(ref_path, map_location='cpu')
        self.image_paths = ref_data['image_paths'] # 이미지 경로는 여기서는 사용하지 않지만, 데이터셋 일관성을 위해 유지
        self.labels = ref_data['labels']
        
        # 여러 모델들의 pre-computed logit 불러오기
        model_names = list(MODELS_TO_USE.keys())
        all_logits = []
        logging.info(f"Loading pre-computed {split} logits for models: {model_names}")
        for model_name in model_names:
            safe_model_name = model_name.replace('/', '_')
            logit_file = f"{split}_set_{safe_model_name}_seed{seed}.pt"
            logit_path = os.path.join(stage1_output_dir, logit_file)
            if not os.path.exists(logit_path):
                raise FileNotFoundError(f"Logit file not found for model {model_name} at: {logit_path}")
            
            model_data = torch.load(logit_path, map_location='cpu')
            all_logits.append(model_data['logits'].float().unsqueeze(1))  # logit (N,C) -> (N,1,C)
        
        self.precomputed_logits = torch.cat(all_logits, dim=1)  # (N, num_models, C) 형태로 stack
        logging.info(f"Stacked pre-computed logits shape: {self.precomputed_logits.shape}")

        assert len(self.image_paths) == len(self.precomputed_logits), "Mismatch between images and logits count."
            
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 이 시나리오에서는 실제 이미지를 로드할 필요가 없습니다.
        # 필요한 것은 precomputed_logits와 label 뿐입니다.
        label = self.labels[idx]
        logits = self.precomputed_logits[idx]
        return logits, label


def evaluate_1_1_ensemble(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    log_file = os.path.join(args.output_dir, f"simple_1_1_ensemble_seed{args.seed}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler()]
    )
    
    logging.info(f"Starting 1:1 ensemble evaluation with args: {args}")
    
    test_dataset = SimpleEnsembleDataset(
        stage1_output_dir=args.stage1_output_dir,
        seed=args.seed,
        split='test'
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=args.num_workers, # 워커 수 설정
        pin_memory=True
    )
    
    evaluator = ClassificationEvaluator()
    evaluator.reset()
    
    logging.info("Starting 1:1 ensemble inference on the test set...")

    num_experts = len(MODELS_TO_USE)
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="1:1 Ensemble Testing")
        for batch_idx, batch in enumerate(progress_bar):
            precomputed_logits_batch, labels = batch
            precomputed_logits_batch = precomputed_logits_batch.to(device)
            labels = labels.to(device)

            # Stage 1 logits are typically not normalized to probabilities yet.
            # Convert logits from each expert to probabilities.
            normalized_expert_probs = F.softmax(precomputed_logits_batch / args.logit_temperature, dim=-1) # (N, num_models, C)

            # Perform 1:1 ensemble: average the probabilities from all experts
            # Since all models in MODELS_TO_USE are implicitly "selected" and weighted 1:1
            # we just sum the probabilities across the model dimension and divide by num_experts.
            final_ensemble_probs = torch.mean(normalized_expert_probs, dim=1) # (N, C)
            
            # Convert final probabilities back to logits for the CrossEntropyLoss-based evaluator.
            final_logits = torch.log(final_ensemble_probs + 1e-9)
            
            evaluator.process(final_logits, labels)
    
    logging.info("--- 1:1 Ensemble Evaluation Complete ---")
    evaluator.evaluate()


def main():
    parser = argparse.ArgumentParser(description="Simple 1:1 Ensemble Evaluation from Pre-computed Logits")
    parser.add_argument('--stage1_output_dir', type=str, required=True, 
                        help="Path to Stage 1 output directory containing pre-computed logits.")
    parser.add_argument('--output_dir', type=str, default='./output/simple_1_1_ensemble_results', 
                        help='Directory to save logs.')
    parser.add_argument('--seed', type=int, default=32, help="Seed used for loading Stage 1 data.")
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for evaluation.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers.')
    parser.add_argument('--logit_temperature', type=float, default=1.0, 
                        help='Temperature to apply to logits before softmax. (e.g., 2.0 was used in original Stage 2)')
    
    args = parser.parse_args()

    evaluate_1_1_ensemble(args)

if __name__ == "__main__":
    main()