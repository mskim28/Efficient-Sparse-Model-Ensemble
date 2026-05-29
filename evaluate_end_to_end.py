# FILE: evaluate_end_to_end.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
import argparse
import logging
import random
import numpy as np
import time
import timm
from PIL import Image, ImageFile

# dassl 라이브러리 및 데이터셋 클래스를 import 합니다.
from dassl.data.datasets import DATASET_REGISTRY
from dassl.config import get_cfg_default
# 필요한 dassl 데이터셋 등록을 위해 import
import datasets.imagenet_a, datasets.imagenet_r, datasets.imagenetv2, datasets.imagenet_sketch
import datasets.caltech101, datasets.dtd, datasets.eurosat, datasets.fgvc_aircraft
import datasets.food101, datasets.oxford_flowers, datasets.oxford_pets, datasets.stanford_cars, datasets.ucf101

ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

def setup_logging(log_file_path):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[logging.FileHandler(log_file_path), logging.StreamHandler()]
    )

# --- [수정] 모델 정의 (학습 스크립트와 동일하게 전체 모델 구조를 가져옴) ---
# Feature Extractor
class OneLayerViT(nn.Module):
    def __init__(self, embed_dim=768, pretrained=True, **kwargs):
        super().__init__()
        # (이전 코드와 동일한 OneLayerViT 클래스 정의 전체를 여기에 복사)
        # ... (이전 코드의 OneLayerViT 클래스 정의 전체가 여기에 있다고 가정) ...
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
        num_patches = (224 // 16) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=12, dim_feedforward=int(embed_dim * 4.0), activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if pretrained: self.load_pretrained("vit_base_patch16_224")
    def load_pretrained(self, vit_ckpt):
        vit = timm.create_model(vit_ckpt, pretrained=True)
        vit.eval()
        with torch.no_grad():
            self.patch_embed.weight.copy_(vit.patch_embed.proj.weight); self.patch_embed.bias.copy_(vit.patch_embed.proj.bias)
            self.pos_embed.copy_(vit.pos_embed[:, 1:, :]); blk = vit.blocks[0]; self_attn = self.transformer.layers[0].self_attn
            self_attn.in_proj_weight.copy_(blk.attn.qkv.weight); self_attn.in_proj_bias.copy_(blk.attn.qkv.bias)
            self_attn.out_proj.weight.copy_(blk.attn.proj.weight); self_attn.out_proj.bias.copy_(blk.attn.proj.bias)
            layer = self.transformer.layers[0]; layer.linear1.weight.copy_(blk.mlp.fc1.weight); layer.linear1.bias.copy_(blk.mlp.fc1.bias)
            layer.linear2.weight.copy_(blk.mlp.fc2.weight); layer.linear2.bias.copy_(blk.mlp.fc2.bias); layer.norm1.weight.copy_(blk.norm1.weight)
            layer.norm1.bias.copy_(blk.norm1.bias); layer.norm2.weight.copy_(blk.norm2.weight); layer.norm2.bias.copy_(blk.norm2.bias)
            self.norm.weight.copy_(vit.norm.weight); self.norm.bias.copy_(vit.norm.bias)
    def forward(self, x):
        x = self.patch_embed(x); x = x.flatten(2).transpose(1, 2); x = x + self.pos_embed
        x = self.transformer(x); x = self.norm(x); return x.mean(dim=1)

# Student Gate Module
class StudentGateModule(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_experts))
    def forward(self, x): return self.mlp(x)

# End-to-End Model
class EndToEndModel(nn.Module):
    def __init__(self, feature_extractor_name, num_experts, pretrained_extractor=True):
        super().__init__()
        if feature_extractor_name == '1_layer_vit_b_16':
            self.feature_extractor = OneLayerViT(pretrained=pretrained_extractor)
            self.feature_dim = 768
        else: raise ValueError(f"Unknown feature extractor: {feature_extractor_name}")
        self.gate_module = StudentGateModule(input_dim=self.feature_dim, num_experts=num_experts)
    def forward(self, image_tensor):
        features = self.feature_extractor(image_tensor)
        gate_logits = self.gate_module(features)
        return gate_logits

# --- [신규] 테스트 데이터셋을 위한 Dataset Wrapper ---
class TestDatasetWrapper(Dataset):
    def __init__(self, datum_list, transform=None):
        self.datum_list = datum_list
        self.transform = transform

    def __len__(self):
        return len(self.datum_list)

    def __getitem__(self, index):
        datum = self.datum_list[index]
        image = Image.open(datum.impath).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, datum.label

def evaluate(args):
    # 로깅 설정
    log_dir = os.path.join(os.path.dirname(args.model_checkpoint_path), "eval_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"eval_log_{args.dataset_name}_{os.path.basename(args.model_checkpoint_path).replace('.pt', '')}.log"
    setup_logging(os.path.join(log_dir, log_filename))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Evaluating on device: {device}, Dataset: {args.dataset_name}")

    # --- [수정] End-to-End 모델 로드 ---
    if not os.path.exists(args.model_checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_checkpoint_path}")
    
    # 모델 아키텍처를 먼저 생성
    model = EndToEndModel(
        feature_extractor_name=args.feature_extractor,
        num_experts=len(args.stage1_original_model_keys)
    ).to(device)

    # 생성된 모델에 학습된 가중치(state_dict)를 로드
    model.load_state_dict(torch.load(args.model_checkpoint_path, map_location="cpu"))
    model.eval()
    logging.info(f"Loaded end-to-end model from: {args.model_checkpoint_path}")

    # --- [수정] 원시 이미지 데이터 로드 ---
    # 1. 이미지 변환기 생성
    data_config = timm.data.resolve_data_config({}, model=model.feature_extractor)
    transform = timm.data.create_transform(**data_config)

    # 2. dassl을 이용해 테스트 데이터셋 로드
    cfg = get_cfg_default()
    cfg.DATASET.NAME = args.dataset_name
    cfg.DATASET.ROOT = args.data_root
    dataset_class = DATASET_REGISTRY.get(args.dataset_name)
    dataset_obj = dataset_class(cfg)
    
    # 3. PyTorch Dataset/DataLoader로 래핑
    val_dataset = TestDatasetWrapper(dataset_obj.test, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    logging.info(f"Loaded test dataset '{args.dataset_name}' with {len(val_dataset)} images.")

    # --- [유지] 전문가(Expert) 모델들의 로짓 로드 ---
    expert_logits_tensors = []
    for model_key in args.stage1_original_model_keys:
        expert_file_path = os.path.join(args.precomputed_test_data_base_dir, args.dataset_name, f"{model_key}_precomputed.pt")
        logging.info(f"Loading expert logits for {model_key} from: {expert_file_path}")
        expert_data = torch.load(expert_file_path, map_location="cpu")
        expert_logits_tensors.append(expert_data['logits'].to(device))

    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Evaluating {args.dataset_name}"):
            images, labels = images.to(device), labels.to(device)

            # --- [수정] Forward Pass ---
            # 이미지를 모델에 통과시켜 바로 게이트 로짓을 얻음
            gate_logits = model(images)
            gate_weights = F.softmax(gate_logits, dim=-1)

            # 전문가 로짓과 앙상블 (이 부분은 기존 로직과 거의 동일)
            batch_expert_logits = torch.stack([logits[:images.size(0)] for logits in expert_logits_tensors], dim=1) # 크기 맞춤
            ensemble_logits = (batch_expert_logits * gate_weights.unsqueeze(-1)).sum(dim=1)
            
            preds = ensemble_logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    acc = correct / total
    logging.info(f"\n--- Final Accuracy for {args.dataset_name}: {acc:.3%} ---\n")
    return acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate End-to-End trained model.")
    parser.add_argument('--model_checkpoint_path', type=str, required=True, help='Path to the trained End-to-End model .pt file.')
    parser.add_argument('--dataset_name', type=str, required=True, help='Name of the specific dataset to evaluate (e.g., ImageNetA).')
    parser.add_argument('--data_root', type=str, default='../../DATA', help='Root directory where datasets are stored.')
    parser.add_argument('--precomputed_test_data_base_dir', type=str, default="/home/minseo0228/PROJECT/PreComputedData/precomputed_test_data", help='Base directory for expert precomputed logits.')
    parser.add_argument('--stage1_original_model_keys', nargs='+', default=["RN50", "RN101", "ViT-B-16", "ViT-B-32", "ViT-L-14", "SigLIP-B"], help='Keys of original Stage 1 models, must match training.')
    parser.add_argument('--feature_extractor', type=str, default='1_layer_vit_b_16', help='Name of the feature extractor used during training.')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size for evaluation.')
    
    evaluate(parser.parse_args())