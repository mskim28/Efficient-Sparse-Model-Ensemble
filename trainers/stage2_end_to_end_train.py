# FILE: train_end_to_end_final.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import logging
from tqdm import tqdm
import argparse
import random
import numpy as np
import timm
from PIL import Image, ImageFile

# Allows loading of truncated image files
ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- FEATURE EXTRACTOR MODEL ---
class OneLayerViT(nn.Module):
    """ 1-layer ViT (patch16-224) - timm pre-trained weights """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        pretrained: bool = True,
        vit_ckpt: str = "vit_base_patch16_224"
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if pretrained:
            self.load_pretrained(vit_ckpt)

    def load_pretrained(self, vit_ckpt: str):
        vit = timm.create_model(vit_ckpt, pretrained=True)
        vit.eval()
        with torch.no_grad():
            self.patch_embed.weight.copy_(vit.patch_embed.proj.weight)
            self.patch_embed.bias.copy_(vit.patch_embed.proj.bias)
            self.pos_embed.copy_(vit.pos_embed[:, 1:, :])
            blk = vit.blocks[0]
            self_attn = self.transformer.layers[0].self_attn
            self_attn.in_proj_weight.copy_(blk.attn.qkv.weight)
            self_attn.in_proj_bias.copy_(blk.attn.qkv.bias)
            self_attn.out_proj.weight.copy_(blk.attn.proj.weight)
            self_attn.out_proj.bias.copy_(blk.attn.proj.bias)
            layer = self.transformer.layers[0]
            layer.linear1.weight.copy_(blk.mlp.fc1.weight)
            layer.linear1.bias.copy_(blk.mlp.fc1.bias)
            layer.linear2.weight.copy_(blk.mlp.fc2.weight)
            layer.linear2.bias.copy_(blk.mlp.fc2.bias)
            layer.norm1.weight.copy_(blk.norm1.weight)
            layer.norm1.bias.copy_(blk.norm1.bias)
            layer.norm2.weight.copy_(blk.norm2.weight)
            layer.norm2.bias.copy_(blk.norm2.bias)
            self.norm.weight.copy_(vit.norm.weight)
            self.norm.bias.copy_(vit.norm.bias)

    def forward(self, pixel_values: torch.Tensor):
        x = self.patch_embed(pixel_values)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x)
        return x.mean(dim=1)

# --- STUDENT GATE MODEL ---
class StudentGateModule(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts)
        )

    def forward(self, x):
        return self.mlp(x)

# --- COMBINED END-TO-END MODEL ---
class EndToEndModel(nn.Module):
    def __init__(self, feature_extractor_name, num_experts, pretrained_extractor=True):
        super().__init__()
        if feature_extractor_name == '1_layer_vit_b_16':
            self.feature_extractor = OneLayerViT(vit_ckpt="vit_base_patch16_224", pretrained=pretrained_extractor)
            self.feature_dim = 768
        else:
            raise ValueError(f"Unknown feature extractor: {feature_extractor_name}")
        
        self.gate_module = StudentGateModule(input_dim=self.feature_dim, num_experts=num_experts)

    def forward(self, image_tensor):
        features = self.feature_extractor(image_tensor)
        gate_logits = self.gate_module(features)
        return gate_logits

# --- UNIFIED DATASET FOR END-TO-END TRAINING ---
class EndToEndTrainingDataset(Dataset):
    def __init__(self, source_features_dir, seed, soft_labels_path, stage1_logits_dir, original_model_keys, transform=None):
        super().__init__()
        self.transform = transform

        source_file = f"train_set_RN50_seed{seed}.pt"
        source_path = os.path.join(source_features_dir, source_file)
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source 16-shot file not found at: {source_path}")
        
        logging.info(f"Loading 16-shot image paths from: {source_path}")
        data = torch.load(source_path, map_location='cpu')
        self.image_paths = data['image_paths']
        self.original_labels = data['labels']
        
        loaded_softlabel_list = torch.load(soft_labels_path, map_location='cpu')
        self.soft_labels_w1 = torch.stack([x[0] for x in loaded_softlabel_list]).float()
        logging.info(f"Loaded Stage 1 soft labels. Shape: {self.soft_labels_w1.shape}")

        self.all_individual_model_logits_stacked = []
        for model_key in original_model_keys:
            precomputed_file_path = os.path.join(stage1_logits_dir, f"{model_key}_precomputed.pt") 
            if not os.path.exists(precomputed_file_path):
                raise FileNotFoundError(f"Missing precomputed logits for {model_key} at {precomputed_file_path}")
            
            data = torch.load(precomputed_file_path, map_location='cpu')
            self.all_individual_model_logits_stacked.append(data['logits'].float())
        
        self.all_individual_model_logits_stacked = torch.stack(self.all_individual_model_logits_stacked, dim=1)
        self.num_classes_img_dataset = self.all_individual_model_logits_stacked.shape[2]
        logging.info(f"Loaded Stage 1 individual model logits. Shape: {self.all_individual_model_logits_stacked.shape}")

        num_samples_imgs = len(self.image_paths)
        num_samples_soft_labels = self.soft_labels_w1.shape[0]
        num_samples_logits = self.all_individual_model_logits_stacked.shape[0]
        if not (num_samples_imgs == num_samples_soft_labels == num_samples_logits):
            raise ValueError(f"Mismatched data lengths: Images ({num_samples_imgs}), Soft labels ({num_samples_soft_labels}), Logits ({num_samples_logits}).")
        
        self.num_models = self.soft_labels_w1.shape[1]
        logging.info(f"Number of models (from soft labels): {self.num_models}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        soft_labels_w1 = self.soft_labels_w1[idx]
        original_label = self.original_labels[idx]
        individual_model_logits = self.all_individual_model_logits_stacked[idx]
        
        return image, soft_labels_w1, original_label, individual_model_logits, idx

# --- LOSS FUNCTION ---
class CombinedLoss(nn.Module):
    def __init__(self, lambda_kl, lambda_ce):
        super().__init__()
        self.lambda_kl = lambda_kl
        self.lambda_ce = lambda_ce
        self.kl_div_loss = nn.KLDivLoss(reduction='batchmean')
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, gate_logits, soft_labels_w1, individual_model_logits_batch, original_labels, confidence_threshold):
        log_prob_gate_logits = F.log_softmax(gate_logits, dim=-1)
        kl_loss = self.kl_div_loss(log_prob_gate_logits, soft_labels_w1)

        gate_weights = F.softmax(gate_logits, dim=-1)
        selected_gate_weights = gate_weights * (gate_weights >= confidence_threshold).float()
        sum_selected_weights = selected_gate_weights.sum(dim=1, keepdim=True) + 1e-8
        normalized_selected_weights = selected_gate_weights / sum_selected_weights
        final_ensemble_logits = (individual_model_logits_batch * normalized_selected_weights.unsqueeze(-1)).sum(dim=1)
        ce_loss = self.ce_loss(final_ensemble_logits, original_labels)

        total_loss = self.lambda_kl * kl_loss + self.lambda_ce * ce_loss
        return total_loss, kl_loss, ce_loss

# --- MAIN TRAINING FUNCTION ---
def train(args):
    log_filename = f"train_log_end2end_seed{args.seed}_kl{str(args.lambda_kl).replace('.', 'p')}.log"
    log_file_path = os.path.join(args.output_dir, log_filename)
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", handlers=[logging.FileHandler(log_file_path), logging.StreamHandler()])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Training on device: {device}")
    logging.info(f"Current Experiment Args: {args}")

    # 1. 모델을 먼저 생성
    # 데이터셋보다 먼저 생성해야 transform을 올바르게 설정할 수 있음
    # num_experts를 알아내기 위해 soft_label 파일을 미리 로드
    teacher_soft_labels = torch.load(args.teacher_softlabel_path, map_location='cpu')
    num_experts = torch.stack([x[0] for x in teacher_soft_labels]).shape[1]
    
    model = EndToEndModel(
        feature_extractor_name=args.feature_extractor,
        num_experts=num_experts,
        pretrained_extractor=True
    ).to(device)
    logging.info(f"Initialized EndToEndModel with '{args.feature_extractor}' extractor.")

    # 2. 생성된 모델 객체를 사용해 데이터 설정을 가져오고 transform 생성
    data_config = timm.data.resolve_data_config({}, model=model.feature_extractor)
    transform = timm.data.create_transform(**data_config)
    logging.info("Created data transform based on the model's configuration.")

    # 3. 데이터셋과 데이터로더 생성
    dataset = EndToEndTrainingDataset(
        source_features_dir=args.source_features_dir,
        seed=args.seed,
        soft_labels_path=args.teacher_softlabel_path,
        stage1_logits_dir=args.stage1_train_logits_dir,
        original_model_keys=args.stage1_original_model_keys,
        transform=transform
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # 4. Optimizer와 Loss Function 설정
    optimizer = AdamW(model.parameters(), lr=args.lr)
    criterion = CombinedLoss(
        lambda_kl=args.lambda_kl,
        lambda_ce=args.lambda_ce
    ).to(device)

    logging.info("Starting end-to-end training...")
    for epoch in range(args.epochs):
        model.train()
        total_loss, total_kl_loss, total_ce_loss = 0.0, 0.0, 0.0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in progress_bar:
            images, soft_labels_w1, original_label, individual_model_logits, _ = batch
            
            images = images.to(device)
            soft_labels_w1 = soft_labels_w1.to(device)
            original_label = original_label.to(device)
            individual_model_logits = individual_model_logits.to(device)

            optimizer.zero_grad()
            gate_logits = model(images)
            
            loss, kl_loss_batch, ce_loss_batch = criterion(
                gate_logits, soft_labels_w1, individual_model_logits, original_label, args.confidence_threshold
            )
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_kl_loss += kl_loss_batch.item()
            total_ce_loss += ce_loss_batch.item()

            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}", "KL": f"{kl_loss_batch.item():.4f}", "CE": f"{ce_loss_batch.item():.4f}"})
            
        avg_loss = total_loss / len(dataloader)
        avg_kl_loss = total_kl_loss / len(dataloader)
        avg_ce_loss = total_ce_loss / len(dataloader)
        
        logging.info(f"Epoch {epoch+1} Summary -> Avg Total Loss: {avg_loss:.4f}, Avg KL Loss: {avg_kl_loss:.4f}, Avg CE Loss: {avg_ce_loss:.4f}")

    # 5. 최종 모델 저장
    model_filename = f'end_to_end_model_seed{args.seed}_final.pt'
    save_path = os.path.join(args.output_dir, model_filename)
    torch.save(model.state_dict(), save_path) 
    logging.info(f"End-to-end training complete. Model saved to: {save_path}")

# --- ARGUMENT PARSER ---
def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end training of Feature Extractor and Student Gate.")
    parser.add_argument('--source_features_dir', type=str, required=True, help="Directory containing train_set...pt files with image paths.")
    parser.add_argument('--teacher_softlabel_path', type=str, required=True, help='Path to Stage 1 soft labels (teacher weights).')
    parser.add_argument('--stage1_train_logits_dir', type=str, required=True, help='Directory with Stage 1 precomputed logits.')
    parser.add_argument('--stage1_original_model_keys', nargs='+', default=["RN50", "RN101", "ViT-B-16"], help='Keys of original Stage 1 models.')
    parser.add_argument('--feature_extractor', type=str, default='1_layer_vit_b_16', help="Name of the feature extractor.")
    parser.add_argument('--seed', type=int, default=14, help="Seed for the 16-shot dataset.")
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate for fine-tuning.')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size.')
    parser.add_argument('--output_dir', type=str, default='./output/end_to_end_experiments', help='Directory to save models and logs.')
    parser.add_argument('--lambda_kl', type=float, default=0.0, help='Weight for KL Divergence Loss.')
    parser.add_argument('--lambda_ce', type=float, default=1.0, help='Weight for Cross-Entropy Loss.')
    parser.add_argument('--confidence_threshold', type=float, default=0, help='Threshold for model selection.')
    
    return parser.parse_args()

if __name__ == "__main__":
    try:
        torch.multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    args = parse_args()
    train(args)