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
from collections import OrderedDict, defaultdict
from sklearn.metrics import f1_score


class OneLayerViT(nn.Module):
    """ 1-layer ViT (patch16-224) - timm pre-trained weights """
    def __init__(self, vit_ckpt="vit_base_patch16_224"):
        super().__init__()
        self.embed_dim = 768
        vit = timm.create_model(vit_ckpt, pretrained=True)
        
        self.patch_embed = vit.patch_embed
        self.pos_embed = nn.Parameter(vit.pos_embed.clone())
        self.cls_token = nn.Parameter(vit.cls_token.clone())
        self.blocks = nn.ModuleList([vit.blocks[0]])     # 첫번째 block만 가져와서 사용하기
        self.norm = vit.norm
        
        # Freeze all parameters initially
        for param in self.parameters():
            param.requires_grad = False
        # Unfreeze only the first block for training
        for param in self.blocks[0].parameters():
            param.requires_grad = True
        logging.info("Initialized 1-layer ViT. Only the first transformer block is trainable.")

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        x = self.patch_embed(x) 
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.blocks[0](x)
        # x = self.norm(x)
        return x[:, 0]


class SparseWeightGenerator(nn.Module):
    def __init__(self, input_dim, num_experts, hidden_dim=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts)
        )
        self.mlp[-1].bias.data.fill_(0)
        logging.info(f"Initialized SparseWeightGenerator: input={input_dim}, hidden={hidden_dim}, output={num_experts}")

    def forward(self, x):
        return self.mlp(x)


class MakeWeights(nn.Module):
    """ The complete student model for Stage 2. """
    def __init__(self, num_experts):
        super().__init__()
        self.feature_extractor = OneLayerViT()
        self.gate_module = SparseWeightGenerator(
            input_dim=self.feature_extractor.embed_dim, 
            num_experts=num_experts
        )

    def forward(self, image_tensor):
        features = self.feature_extractor(image_tensor)
        raw_gate_weights = self.gate_module(features)
        return raw_gate_weights  

# from utils_2 import OneLayerViT, SparseWeightGenerator # 기존 import
# <<< --- 위에서 정의한 ContextAwareGatingHead 클래스를 여기에 추가하거나 import --- >>>

# class MakeWeights(nn.Module):
#     def __init__(self, num_experts):
#         super().__init__()
#         self.feature_extractor = timm.create_model('vit_base_patch16_224', pretrained=True)
#         self.feature_extractor.head = nn.Identity() # 특징 추출을 위해 head를 제거
        
#         feature_dim = self.feature_extractor.embed_dim

#         # --- 기존 Linear 헤드 대신 새로운 모듈로 교체 ---
#         # self.head = nn.Linear(feature_dim, num_experts) # 기존 코드
#         self.head = ContextAwareGatingHead(feature_dim, num_experts) # <<< --- 수정된 부분

#         # 특징 추출기는 얼려서 파라미터 수를 줄이고, 게이팅 헤드만 학습
#         for param in self.feature_extractor.parameters():
#             param.requires_grad = False
        
#     def forward(self, x):
#         # 이미지 특징 추출
#         # timm ViT 모델은 [CLS] 토큰 특징을 반환하지 않으므로, 평균 풀링을 사용하거나 [CLS] 토큰을 직접 추출
#         features = self.feature_extractor.forward_features(x)
        
#         # ViT의 경우, 첫 번째 토큰이 [CLS] 토큰입니다.
#         cls_token_feature = features[:, 0]
        
#         # 새로운 헤드를 통과시켜 gate weight 계산
#         raw_gate_weights = self.head(cls_token_feature)
#         return raw_gate_weights


# class ContextAwareGatingHead(nn.Module):
#     def __init__(self, feature_dim, num_experts):
#         super().__init__()
#         self.num_experts = num_experts
#         self.feature_dim = feature_dim

#         # 1. 각 전문가의 '정체성'을 나타내는 학습 가능한 임베딩 벡터 생성
#         # 이 벡터들이 각 전문가의 '전문 분야'를 학습하게 됩니다.
#         self.expert_embeddings = nn.Parameter(torch.randn(num_experts, feature_dim))

#         # Optional: 안정적인 학습을 위한 LayerNorm
#         self.query_norm = nn.LayerNorm(feature_dim)
#         self.key_norm = nn.LayerNorm(feature_dim)

#     def forward(self, image_features):
#         # image_features shape: (N, feature_dim)
        
#         # 2. 이미지 특징(Query)과 전문가 임베딩(Key)을 정규화
#         q = self.query_norm(image_features)
#         k = self.key_norm(self.expert_embeddings)

#         # 3. 어텐션 스코어 계산 (Dot-Product Attention)
#         # 이미지 특징(q)과 각 전문가 임베딩(k) 간의 유사도를 계산합니다.
#         # (N, feature_dim) @ (feature_dim, num_experts) -> (N, num_experts)
#         # 이 결과가 바로 각 전문가에 대한 raw gate weight가 됩니다.
#         raw_gate_weights = torch.matmul(q, k.t())

#         return raw_gate_weights


