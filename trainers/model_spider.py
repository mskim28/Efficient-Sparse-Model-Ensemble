# 파일 이름: model_spider.py

import os
import argparse
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np
import timm
from PIL import Image, ImageFile
from collections import OrderedDict
from evaluator import ClassificationEvaluator # Assuming this is a pre-existing evaluator

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- Configuration: Define the Model Zoo ---
MODELS_TO_USE = OrderedDict({
    "RN50":      {"type": "clip", "id": "RN50"},
    "RN101":     {"type": "clip", "id": "RN101"},
    "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
    "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"},
    "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
})

# --- Part 1: Core Components of MODEL SPIDER ---

class TaskEncoder:
    """
    Encodes a task into a set of 'task tokens'.
    This corresponds to creating μ(T) using a frozen general extractor (ψ) as per the paper.
    The task token is the mean feature vector for each class in the task.
    """
    def __init__(self, device):
        self.device = device
        logging.info("Initializing frozen task encoder (ViT-Base)...")
        self.feature_extractor = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0).to(self.device)
        self.feature_extractor.eval()
        data_config = timm.data.resolve_data_config({}, model=self.feature_extractor)
        self.transform = timm.data.create_transform(**data_config)

    @torch.no_grad()
    def encode(self, images, labels):
        features = self.feature_extractor(images.to(self.device))
        unique_labels = torch.unique(labels)
        class_tokens = []
        for label in unique_labels:
            class_mask = (labels == label)
            class_features = features[class_mask]
            mean_feature = class_features.mean(dim=0)
            class_tokens.append(mean_feature)
        return torch.stack(class_tokens)

class ModelSpiderNetwork(nn.Module):
    """
    The main network that learns model tokens and a similarity measure.
    It holds learnable model tokens (θ_m) and a Transformer-based similarity
    module to rank PTMs for a given task token.
    """
    def __init__(self, num_models, embedding_dim=768):
        super().__init__()
        self.num_models = num_models
        self.embedding_dim = embedding_dim
        # Learnable model tokens (θ_m), one for each PTM in the zoo.
        self.model_tokens = nn.Parameter(torch.randn(num_models, embedding_dim))
        # Transformer-based similarity measure.
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=8, dim_feedforward=embedding_dim * 4,
            dropout=0.1, activation='relu', batch_first=True
        )
        self.similarity_transformer = nn.TransformerEncoder(transformer_layer, num_layers=1)
        # Final FC layer to project the transformer output to a scalar similarity score.
        self.similarity_head = nn.Linear(embedding_dim, 1)

    def forward(self, task_tokens):
        scores = []
        for i in range(self.num_models):
            model_token = self.model_tokens[i].unsqueeze(0)
            # Input to transformer: [model_token, class_token_1, class_token_2, ...]
            input_sequence = torch.cat([model_token, task_tokens], dim=0).unsqueeze(0)
            transformer_output = self.similarity_transformer(input_sequence)
            # The output corresponding to the model token's position is used for scoring.
            model_output_embedding = transformer_output[:, 0, :]
            score = self.similarity_head(model_output_embedding)
            scores.append(score)
        return torch.cat(scores).squeeze()

class ListwiseRankingLoss(nn.Module):
    """
    Implements the listwise ranking loss from the paper (Equation 4).
    """
    def __init__(self):
        super().__init__()

    def forward(self, predicted_scores, ground_truth_ranks):
        sorted_scores = predicted_scores[ground_truth_ranks]
        log_probs = F.log_softmax(sorted_scores, dim=0)
        return -torch.sum(log_probs)

# --- Part 2: Mock Data and Pre-computed Logits ---

class PrecomputedLogitsDataset(Dataset):
    """
    A simple dataset to hold pre-computed logits and labels for the TEST set.
    """
    def __init__(self, stage1_output_dir, seed):
        model_names = list(MODELS_TO_USE.keys())
        all_logits = []
        
        ref_file = f"test_set_{model_names[0].replace('/', '_')}_seed{seed}.pt"
        ref_path = os.path.join(stage1_output_dir, ref_file)
        if not os.path.exists(ref_path):
            raise FileNotFoundError(f"Reference test data file not found at: {ref_path}")
        ref_data = torch.load(ref_path, map_location='cpu')
        self.labels = ref_data['labels']

        logging.info(f"Loading ALL pre-computed test logits for models: {model_names}")
        for model_name in model_names:
            safe_model_name = model_name.replace('/', '_')
            logit_file = f"test_set_{safe_model_name}_seed{seed}.pt"
            logit_path = os.path.join(stage1_output_dir, logit_file)
            if not os.path.exists(logit_path):
                 raise FileNotFoundError(f"Logit file not found at: {logit_path}")
            model_data = torch.load(logit_path, map_location='cpu')
            all_logits.append(model_data['logits'].float().unsqueeze(1))
            
        self.precomputed_logits = torch.cat(all_logits, dim=1)
        logging.info(f"Loaded and stacked pre-computed test logits with shape: {self.precomputed_logits.shape}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.precomputed_logits[idx], self.labels[idx]

def create_mock_training_data(num_tasks, task_size, num_classes, image_dir):
    """
    Creates mock training data to simulate having historical tasks.
    """
    logging.info(f"Creating {num_tasks} mock training tasks...")
    all_image_files = [os.path.join(dp, f) for dp, dn, fn in os.walk(os.path.expanduser(image_dir)) for f in fn if f.lower().endswith(('jpg', 'jpeg', 'png'))]
    if not all_image_files:
        raise ValueError(f"No images found in mock image directory: {image_dir}")

    mock_tasks = []
    for _ in range(num_tasks):
        sampled_indices = np.random.choice(len(all_image_files), task_size, replace=False)
        task_image_paths = [all_image_files[i] for i in sampled_indices]
        task_labels = torch.randint(0, num_classes, (task_size,))
        # Generate a random ground-truth ranking for the PTMs for this task.
        gt_ranking = torch.randperm(len(MODELS_TO_USE))
        
        mock_tasks.append({
            'paths': task_image_paths,
            'labels': task_labels,
            'gt_ranking': gt_ranking
        })
    return mock_tasks

# --- Part 3: Trainer and Main Execution Logic ---

class ModelSpiderTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(args.output_dir, exist_ok=True)
        
        log_file = os.path.join(args.output_dir, f"model_spider_run_seed{args.seed}.log")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler()]
        )
        logging.info(f"MODEL SPIDER training started with args: {args}")

        self.num_experts = len(MODELS_TO_USE)
        self.model = ModelSpiderNetwork(num_models=self.num_experts).to(self.device)
        self.task_encoder = TaskEncoder(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=args.lr)
        self.criterion = ListwiseRankingLoss().to(self.device)
        self.evaluator = ClassificationEvaluator()
        self.model_save_path = os.path.join(self.args.output_dir, f"model_spider_seed{self.args.seed}.pt")

    def train(self):
        mock_training_tasks = create_mock_training_data(
            num_tasks=100, task_size=50, num_classes=10, image_dir=self.args.mock_image_dir
        )
        
        logging.info("Starting MODEL SPIDER training loop...")
        self.model.train()
        
        for epoch in range(self.args.epochs):
            total_loss = 0
            progress_bar = tqdm(mock_training_tasks, desc=f"Epoch {epoch+1}/{self.args.epochs}")
            
            for task in progress_bar:
                self.optimizer.zero_grad()
                task_images = [self.task_encoder.transform(Image.open(p).convert("RGB")) for p in task['paths']]
                task_images = torch.stack(task_images)
                task_tokens = self.task_encoder.encode(task_images, task['labels']).to(self.device)
                predicted_scores = self.model(task_tokens)
                gt_ranking = task['gt_ranking'].to(self.device)
                loss = self.criterion(predicted_scores, gt_ranking)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})
                
            avg_loss = total_loss / len(mock_training_tasks)
            logging.info(f"Epoch {epoch+1} Summary -> Avg Ranking Loss: {avg_loss:.4f}")

        logging.info(f"Training finished. Saving model to {self.model_save_path}")
        torch.save(self.model.state_dict(), self.model_save_path)

    def test(self):
        logging.info(f"--- Starting Test Phase on {self.args.dataset_name} ---")
        if not os.path.exists(self.model_save_path):
            logging.error(f"Model file not found at {self.model_save_path}. Please train the model first.")
            return

        self.model.load_state_dict(torch.load(self.model_save_path))
        self.model.eval()

        precomputed_logits_dataset = PrecomputedLogitsDataset(self.args.stage1_output_dir, self.args.seed)
        precomputed_logits_loader = DataLoader(precomputed_logits_dataset, batch_size=self.args.batch_size, num_workers=4)
        
        # In a real-world scenario, you would load the actual test images to create the task token.
        # For this example, we create a simplified mock test token as loading all test images can be memory-intensive.
        logging.warning("Creating a MOCK test task token for demonstration. For higher accuracy, load actual test images.")
        mock_test_images = [self.task_encoder.transform(Image.new("RGB", (224, 224))) for _ in range(100)]
        mock_test_labels = torch.randint(0, 100, (100,))
        
        logging.info("Encoding the test set into a single task token...")
        with torch.no_grad():
             test_task_token = self.task_encoder.encode(torch.stack(mock_test_images), mock_test_labels).to(self.device)
        
        logging.info("Calculating similarity scores to rank PTMs...")
        with torch.no_grad():
            similarity_scores = self.model(test_task_token)
        
        ranked_indices = torch.argsort(similarity_scores, descending=True)
        selected_indices = ranked_indices[:self.args.top_k_ensemble]
        
        model_names = list(MODELS_TO_USE.keys())
        selected_models = [model_names[i] for i in selected_indices]
        scores_for_selected = similarity_scores[selected_indices].cpu().numpy()

        logging.info(f"\n+++ Top {self.args.top_k_ensemble} PTMs Selected for {self.args.dataset_name} +++")
        for i, model_name in enumerate(selected_models):
            logging.info(f"  - Rank {i+1}: {model_name} (Similarity: {scores_for_selected[i]:.4f})")
        logging.info("++++++++++++++++++++++++++++++++++++++++++++++\n")
        
        logging.info(f"Evaluating the ensemble of the top {self.args.top_k_ensemble} selected models...")
        self.evaluator.reset()
        
        # class ModelSpiderTrainer 의 test 함수 내부

        with torch.no_grad():
            for logits_batch, labels_batch in tqdm(precomputed_logits_loader, desc=f"Evaluating Ensemble on {self.args.dataset_name}"):
                # a. Select the logits only from the chosen models
                # logits_batch를 GPU로 보낸 후 인덱싱 수행
                selected_logits = logits_batch.to(self.device)[:, selected_indices, :] # <--- 이렇게 수정
                
                # b. Simple average ensemble of the selected models' logits
                ensemble_logits = torch.mean(selected_logits, dim=1)
                self.evaluator.process(ensemble_logits, labels_batch.to(self.device))
                
        logging.info(f"--- Final Performance of the Top-{self.args.top_k_ensemble} Ensemble ---")
        self.evaluator.evaluate()

def main():
    parser = argparse.ArgumentParser(description="MODEL SPIDER: Train and Evaluate PTM Ranker")
    parser.add_argument('--stage1_output_dir', type=str, default=None, help="Path to directory with pre-computed test logits (required for --eval_only).")
    parser.add_argument('--mock_image_dir', type=str, help="Path to a directory of images for creating mock training tasks (required for --train).")
    parser.add_argument('--output_dir', type=str, default='./output/model_spider_results', help='Directory to save models and logs.')
    parser.add_argument('--seed', type=int, default=32, help="Seed for loading data.")
    
    parser.add_argument('--train', action='store_true', help='Run training for the ranker.')
    parser.add_argument('--eval_only', action='store_true', help='Run evaluation only (model selection and ensemble).')
    
    parser.add_argument('--dataset_name', type=str, default='unknown_dataset', help='Name of the test dataset for logging purposes.')
    
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate for the ranker.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for test set evaluation.')
    parser.add_argument('--top_k_ensemble', type=int, default=3, help='Number of top-ranked models to include in the final ensemble.')

    args = parser.parse_args()

    # --- Argument validation ---
    if args.train and not args.mock_image_dir:
        parser.error("--mock_image_dir is required when using --train.")
    if args.eval_only and not args.stage1_output_dir:
        parser.error("--stage1_output_dir is required when using --eval_only.")
    if not args.train and not args.eval_only:
        parser.error("You must specify either --train or --eval_only mode.")
    if not 1 <= args.top_k_ensemble <= len(MODELS_TO_USE):
        raise ValueError(f"--top_k_ensemble must be between 1 and {len(MODELS_TO_USE)}")

    trainer = ModelSpiderTrainer(args)
    
    if args.train:
        trainer.train()
    elif args.eval_only:
        trainer.test()

if __name__ == "__main__":
    main()