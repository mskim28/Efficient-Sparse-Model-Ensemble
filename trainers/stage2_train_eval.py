
# import os
# import argparse
# import logging
# import torch
# import json
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR 
# from tqdm import tqdm
# import numpy as np
# import pandas as pd

# import timm
# from PIL import Image, ImageFile
# from collections import OrderedDict, defaultdict
# from sklearn.metrics import f1_score
# from evaluator import ClassificationEvaluator
# from utils_2 import OneLayerViT, SparseWeightGenerator, MakeWeights
# from collections import defaultdict, Counter




# class Stage2Dataset(Dataset):
#     def __init__(self, stage1_output_dir, seed, split, transform=None):
#         self.transform = transform
#         self.split = split
        
#         # ref_file = f"{split}_set_RN50_seed{seed}.pt"
#         ref_file = f"{split}_set_ViT-B-16_seed{seed}.pt"  ## seed에 있는 image 사용하기 위한 ref
#         ref_path = os.path.join(stage1_output_dir, ref_file)
#         if not os.path.exists(ref_path):
#             raise FileNotFoundError(f"Reference data file not found at: {ref_path}")
        
#         logging.info(f"Loading image paths and labels from: {ref_path}") # ref model에서 image_path와 label 읽어오기 (동일한 seed에 해당하는 16-shot image)
#         ref_data = torch.load(ref_path, map_location='cpu')
#         self.image_paths = ref_data['image_paths']
#         self.labels = ref_data['labels']
        
#         # 여러 모델들의 logit 불러오기
#         model_names = list(MODELS_TO_USE.keys())
#         all_logits = []
#         logging.info(f"Loading pre-computed {split} logits for models: {model_names}")
#         for model_name in model_names:
#             safe_model_name = model_name.replace('/', '_')
#             logit_file = f"{split}_set_{safe_model_name}_seed{seed}.pt"
#             logit_path = os.path.join(stage1_output_dir, logit_file)
#             if not os.path.exists(logit_path):
#                 raise FileNotFoundError(f"Logit file not found for model {model_name} at: {logit_path}")
            
#             model_data = torch.load(logit_path, map_location='cpu')
#             all_logits.append(model_data['logits'].float().unsqueeze(1))  # logit (N,C) -> (N,1,C)로 바꾸고 list에 저장
        
#         self.precomputed_logits = torch.cat(all_logits, dim=1)  # (N, num_models, C) 형태로 stack  N: batch size, C: num class
#         logging.info(f"Stacked pre-computed logits shape: {self.precomputed_logits.shape}")

#         if split == 'train':
#             soft_label_file = f"soft_labels_train_gate-sample_aware_seed{seed}.pt"
#             soft_label_path = os.path.join(stage1_output_dir, soft_label_file)
#             # if not os.path.exists(soft_label_path):
#             #     raise FileNotFoundError(f"Teacher soft labels not found at: {soft_label_path}")
                
#             logging.info(f"Loading teacher soft labels from: {soft_label_path}")
#             loaded_soft_labels = torch.load(soft_label_path, map_location='cpu')  # loaded_soft_labels: 리스트 형태의 soft label들 
#             self.soft_labels = torch.stack([x[0] for x in loaded_soft_labels]).float() # -> 첫번째 원소만 추출하여 stack
#             logging.info(f"Loaded teacher soft labels shape: {self.soft_labels.shape}")
#             assert len(self.image_paths) == len(self.soft_labels), "Mismatch between images and soft labels count."
            
#         assert len(self.image_paths) == len(self.precomputed_logits), "Mismatch between images and logits count."
            
#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         path = self.image_paths[idx]
#         image = Image.open(path).convert("RGB")
#         if self.transform:
#             image = self.transform(image)
        
#         label = self.labels[idx]
#         logits = self.precomputed_logits[idx]
        
        
#         if self.split == 'train':
#             soft_label = self.soft_labels[idx] 
#             return image, label, logits, soft_label
#         else:
#             return image, label, logits, path


# class CombinedLoss(nn.Module):
#     def __init__(self, loss_type, lambda_load, lambda_sparsity, selection_mode, top_k, confidence_threshold=0.0):
#         super().__init__()
#         self.loss_type = loss_type.upper()
#         self.lambda_load = lambda_load
#         self.lambda_sparsity = lambda_sparsity
        
#         self.selection_mode = selection_mode
#         self.top_k = top_k
#         self.confidence_threshold = confidence_threshold
        
#         self.ce_loss_fn = nn.CrossEntropyLoss()
        
#         log_msg = (
#             f"CombinedLoss Initialized -> Type: {self.loss_type}, "
#             f"Load : {self.lambda_load if 'LOAD' in self.loss_type else 'N/A'}, "
#             f"Sparsity : {self.lambda_sparsity if 'SPARSITY' in self.loss_type else 'N/A'}, "
#             f"Selection: {self.selection_mode.upper()}"
#         )
#         if self.selection_mode == 'topk':
#             log_msg += f" (k={self.top_k})"
#         else:
#             log_msg += f" (threshold={self.confidence_threshold})"
#         logging.info(log_msg)

#     def forward(self, raw_gate_weights, precomputed_logits_batch, ground_truth_labels):
        
#         softmax_gate_weights = F.softmax(raw_gate_weights, dim=-1)

#         if self.selection_mode == 'topk':
#             _, topk_indices = torch.topk(softmax_gate_weights, k=self.top_k, dim=1)
#             selected_mask = torch.zeros_like(softmax_gate_weights).scatter_(1, topk_indices, 1)
#         else:  # 'confidence' mode
#             selected_mask = (softmax_gate_weights >= self.confidence_threshold).float()

#         # import pdb; pdb.set_trace()

#         # selected_gate_weights_2d = raw_gate_weights[selected_mask]
#         # selected_gate_weights_2d = F.softmax(selected_gate_weights_2d, dim=-1)
#         selected_gate_weights_2d = softmax_gate_weights * selected_mask

#         sum_selected_weights = selected_gate_weights_2d.sum(dim=1, keepdim=True) + 1e-8
#         normalized_selected_weights_2d = selected_gate_weights_2d / sum_selected_weights
#         final_gate_weights = normalized_selected_weights_2d.unsqueeze(-1)  # (N, num_models, 1)

#         normalized_expert_probs = F.softmax(precomputed_logits_batch, dim=-1)  ### logit normalized
#         # import pdb;
#         # pdb.set_trace()
        
#         final_ensemble_probs = (normalized_expert_probs * final_gate_weights).sum(dim=1)
#         final_ensemble_logits = torch.log(final_ensemble_probs + 1e-9)

#         ce_loss = self.ce_loss_fn(final_ensemble_probs, ground_truth_labels)
#         # import pdb; pdb.set_trace()
#         # ce_loss = -(ground_truth_labels * final_ensemble_logits).mean()
#         total_loss = ce_loss
#         loss_components = {'ce': ce_loss}

#         if 'LOAD' in self.loss_type:
#             importance_per_expert = torch.mean(softmax_gate_weights, dim=0)
#             load_balancing_loss = torch.sum(importance_per_expert**2) * softmax_gate_weights.shape[1]
#             total_loss += self.lambda_load * load_balancing_loss
#             loss_components['load'] = load_balancing_loss

#         if 'SPARSITY' in self.loss_type:
#             entropy_per_sample_for_sparsity = -torch.sum(softmax_gate_weights * torch.log(softmax_gate_weights + 1e-8), dim=1)
#             sparsity_loss = torch.mean(entropy_per_sample_for_sparsity)
#             total_loss += self.lambda_sparsity * sparsity_loss
#             loss_components['sparsity'] = sparsity_loss
            
#         return total_loss, loss_components, selected_mask


# def log_batch_weights(logger, epoch, batch_idx, raw_weights, softmax_weights, selection_mode, top_k, confidence_threshold, split='Train', csv_log=None, labels=None):
#     """Logs the weights for all samples in a batch to a dedicated file and optionally collects them for CSV."""
#     header = f"--- {split} | Epoch {epoch + 1}, Batch {batch_idx + 1} ---"
#     logger.info(header)

#     batch_size = raw_weights.shape[0]
#     model_names = list(MODELS_TO_USE.keys())
    
#     if selection_mode == 'topk':
#         selection_criteria_str = f"Top-K (k={top_k})"
#     else:
#         selection_criteria_str = f"Conf > {confidence_threshold}"

#     raw_w_width = len(model_names) * 10
#     smax_w_width = len(model_names) * 10

#     log_header = (
#         f"{'Sample':>6} | "
#         f"{'Raw weights':<{raw_w_width}} | "
#         f"{'Softmax Weights':<{smax_w_width}} | "
#         f"Selected Models ({selection_criteria_str})"
#     )
#     logger.info("-" * (len(log_header) + 5))
#     logger.info(log_header)
#     logger.info("-" * (len(log_header) + 5))

#     for i in range(batch_size):
#         raw_w = raw_weights[i].detach().cpu().numpy()
#         softmax_w = softmax_weights[i].detach().cpu().numpy()
        
#         if selection_mode == 'topk':
#             selected_indices = np.argsort(softmax_w)[-top_k:]
#             selected_models = [model_names[j] for j in selected_indices]
#         else: # 'confidence'
#             selected_models = [model_names[j] for j, w in enumerate(softmax_w) if w >= confidence_threshold]

#         selected_str = ", ".join(selected_models) if selected_models else "None"
#         raw_w_str = ' '.join([f'{x:8.4f}' for x in raw_w])
#         softmax_w_str = ' '.join([f'{x:8.4f}' for x in softmax_w])
        
#         log_line = f"{i:>6} | [{raw_w_str:<{raw_w_width-2}}] | [{softmax_w_str:<{smax_w_width-2}}] | {selected_str}"
#         logger.info(log_line)

#         if csv_log is not None and labels is not None:
#             label_val = labels[i].item() if isinstance(labels[i], torch.Tensor) else labels[i]
#             csv_log.append({
#                 "epoch": epoch + 1,
#                 "batch_idx": batch_idx + 1,
#                 "sample_idx": i,
#                 "label": label_val,
#                 "selected_models": "+".join(sorted(selected_models)) # Sort for consistency
#             })

#     logger.info("=" * (len(log_header) + 5) + "\n")


# MODELS_TO_USE = OrderedDict({
    
#     "ViT-L-14-openai-336":                {"type": "open_clip", "id": ("ViT-L-14-336", "openai")},
#     "ViT-L-14-laion400m":                 {"type": "open_clip", "id": ("ViT-L-14", "laion400m_e31")},
#     "ViT-L-14-datacomp_xl":               {"type": "open_clip", "id": ("ViT-L-14", "datacomp_xl_s13b_b90k")}, ###
#     "ViT-L-14-commonpool_xl":             {"type": "open_clip", "id": ("ViT-L-14", "commonpool_xl_clip_s13b_b90k")},
#     "ViT-L-14-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "metaclip_fullcc")},
#     "ViT-L-14-quickgelu-dfn2b":           {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "dfn2b")},
#     # "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"},
#     "convnext_large_d-laion2b_augreg":    {"type": "open_clip", "id": ("convnext_large_d", "laion2b_s26b_b102k_augreg")},
#     "convnext_large_d_320-laion2b_ft":    {"type": "open_clip", "id": ("convnext_large_d_320", "laion2b_s29b_b131k_ft")},
#     "EVA02-L-14-336-merged2b":            {"type": "open_clip", "id": ("EVA02-L-14-336", "merged2b_s6b_b61k")},


    
#     "RN50":      {"type": "clip", "id": "RN50"},
#     "RN101":     {"type": "clip", "id": "RN101"},
#     "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
#     "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
#     # "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
    
#     "RN50-cc12m":               {"type": "open_clip", "id": ("RN50", "cc12m")},
#     # "RN101-yfcc15m":            {"type": "open_clip", "id": ("RN101", "yfcc15m")},
#     "RN101-quickgelu-openai":   {"type": "open_clip", "id": ("RN101-quickgelu", "openai")},
#     # "RN101-quickgelu-yfcc15m":  {"type": "open_clip", "id": ("RN101-quickgelu", "yfcc15m")},
#     "RN50x4-openai":            {"type": "open_clip", "id": ("RN50x4", "openai")},
#     "RN50x64-openai":           {"type": "open_clip", "id": ("RN50x64", "openai")},

#     # ViT-B-32 계열
#     "ViT-B-32-laion2b_e16":               {"type": "open_clip", "id": ("ViT-B-32", "laion2b_e16")},
#     "ViT-B-32-datacomp_xl":               {"type": "open_clip", "id": ("ViT-B-32", "datacomp_xl_s13b_b90k")},
#     # "ViT-B-32-commonpool_m":              {"type": "open_clip", "id": ("ViT-B-32", "commonpool_m_clip_s128m_b4k")},
#     "ViT-B-32-256-datacomp_s34b":         {"type": "open_clip", "id": ("ViT-B-32-256", "datacomp_s34b_b86k")},
#     "ViT-B-32-quickgelu-laion400m":       {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "laion400m_e31")},
#     "ViT-B-32-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "metaclip_fullcc")},

#     # ViT-B-16 계열
#     "ViT-B-16-laion2b":                   {"type": "open_clip", "id": ("ViT-B-16", "laion2b_s34b_b88k")},
#     "ViT-B-16-datacomp_l":                {"type": "open_clip", "id": ("ViT-B-16", "datacomp_l_s1b_b8k")},
#     "ViT-B-16-commonpool_l":              {"type": "open_clip", "id": ("ViT-B-16", "commonpool_l_laion_s1b_b8k")},
#     "ViT-B-16-dfn2b":                     {"type": "open_clip", "id": ("ViT-B-16", "dfn2b")},
#     "ViT-B-16-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-16-quickgelu", "metaclip_fullcc")},
#     "ViT-B-16-plus-240-laion400m":        {"type": "open_clip", "id": ("ViT-B-16-plus-240", "laion400m_e31")},
    
   
    
#     # # ViT-L-14 계열
   
    
#     # # 기타 아키텍처
#     "roberta-ViT-B-32-laion2b":           {"type": "open_clip", "id": ("roberta-ViT-B-32", "laion2b_s12b_b32k")},
#     "xlm-roberta-base-ViT-B-32-laion5b":  {"type": "open_clip", "id": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k")},
#     "convnext_base_w-laion2b":            {"type": "open_clip", "id": ("convnext_base_w", "laion2b_s13b_b82k")},
#     "convnext_base_w_320-laion_aesthetic":{"type": "open_clip", "id": ("convnext_base_w_320", "laion_aesthetic_s13b_b82k")},
    
    
#     # # CoCa 모델
#     "coca_ViT-B-32-laion2b":              {"type": "open_clip", "id": ("coca_ViT-B-32", "laion2b_s13b_b90k")},
    
#     # # EVA 모델
#     "EVA02-B-16-merged2b":                {"type": "open_clip", "id": ("EVA02-B-16", "merged2b_s8b_b131k")},


# })



# class Stage2Trainer:
#     def __init__(self, args):
#         self.args = args
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         os.makedirs(args.output_dir, exist_ok=True)
        
#         log_file = os.path.join(args.output_dir, f"stage2_run_seed{args.seed}.log")
#         logging.basicConfig(
#             level=logging.INFO,
#             format="%(asctime)s [%(levelname)s] %(message)s",
#             handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler()]
#         )
        
#         self.train_weights_logger = self.setup_weights_logger('train_weights_logger', f"stage2_train_weights_seed{args.seed}.txt", mode='w')
#         self.test_weights_logger = self.setup_weights_logger('test_weights_logger', f"stage2_test_weights_seed{args.seed}.txt", mode='w')

#         logging.info(f"Stage 2 training started with args: {args}")
        
#         self.num_experts = len(MODELS_TO_USE)
#         self.model = MakeWeights(num_experts=self.num_experts).to(self.device)

#         data_config = timm.data.resolve_data_config({}, model=self.model.feature_extractor)
#         self.transform = timm.data.create_transform(**data_config)

#         self.optimizer = AdamW(self.model.parameters(), lr=args.lr)
        
#         self.scheduler = None
#         if args.scheduler == 'cosine':
#             self.scheduler = CosineAnnealingLR(self.optimizer, T_max=args.epochs)
#             logging.info("Using CosineAnnealingLR scheduler.")
#         elif args.scheduler == 'step':
#             self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.1) ###
#             logging.info("Using StepLR scheduler.")
        
#         self.criterion = CombinedLoss(
#             loss_type=args.loss_type, 
#             lambda_load=args.lambda_load, 
#             lambda_sparsity=args.lambda_sparsity,
#             selection_mode=args.selection_mode,
#             top_k=args.top_k,
#             confidence_threshold=args.confidence_threshold
#         ).to(self.device)

#         self.evaluator = ClassificationEvaluator()
#         self.model_save_path = os.path.join(self.args.output_dir, f"stage2_student_model_seed{self.args.seed}.pt")
#         self.summary_file_path = os.path.join(self.args.output_dir, f"temp_accuracy_summary_seed{self.args.seed}.txt")

#     def setup_weights_logger(self, logger_name, file_name, mode='w'):
#         logger = logging.getLogger(logger_name)
#         logger.setLevel(logging.INFO)
#         logger.propagate = False  

#         if logger.hasHandlers():
#             logger.handlers.clear()
            
#         log_file_path = os.path.join(self.args.output_dir, file_name)
#         file_handler = logging.FileHandler(log_file_path, mode=mode)
#         file_handler.setFormatter(logging.Formatter('%(message)s'))
#         logger.addHandler(file_handler)
#         return logger

#     def train(self):
#         csv_log = []
#         logging.info("Setting up training dataset...")
#         train_dataset = Stage2Dataset(
#             stage1_output_dir=self.args.stage1_output_dir,
#             seed=self.args.seed,
#             split='train',
#             transform=self.transform
#         )
#         train_loader = DataLoader(
#             train_dataset, batch_size=self.args.batch_size, shuffle=True, 
#             num_workers=4, pin_memory=True
#         )

#         logging.info("Starting training loop...")
#         for epoch in range(self.args.epochs):
#             self.model.train()
            
#             epoch_total_loss = 0
#             epoch_loss_components = defaultdict(float)
#             total_selected_counts = torch.zeros(self.num_experts, device=self.device)
#             total_samples = 0

#             progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}")
#             for batch_idx, batch in enumerate(progress_bar):
#                 images, labels, logits, soft_labels = batch
#                 images = images.to(self.device)
#                 labels = labels.to(self.device)
#                 logits = logits.to(self.device)

#                 self.optimizer.zero_grad()
#                 raw_gate_weights = self.model(images)
#                 total_loss, loss_components, selected_mask = self.criterion(raw_gate_weights /10, logits /2, labels)  ### temperature 1, temperature 2
                
#                 total_loss.backward()
#                 self.optimizer.step()

#                 softmax_weights = F.softmax(raw_gate_weights /10, dim=-1) ## log 기록을 위한 softmax ### temperature 1
                
#                 log_batch_weights(
#                     logger=self.train_weights_logger,
#                     epoch=epoch,
#                     batch_idx=batch_idx,
#                     raw_weights=raw_gate_weights,
#                     softmax_weights=softmax_weights,
#                     selection_mode=self.args.selection_mode,
#                     top_k=self.args.top_k,
#                     confidence_threshold=self.args.confidence_threshold,
#                     split='Train',
#                     csv_log=csv_log,
#                     labels=labels
#                 )

#                 epoch_total_loss += total_loss.item()
#                 for key, value in loss_components.items():
#                     epoch_loss_components[key] += value.item()
                
#                 total_selected_counts += selected_mask.sum(dim=0)
#                 total_samples += images.shape[0]
                
#                 current_lr = self.optimizer.param_groups[0]['lr']
#                 postfix_str = f"LR: {current_lr:.1e} | Loss: {total_loss.item():.4f} | " + " | ".join([f"{k.upper()}: {v.item():.4f}" for k, v in loss_components.items()])
#                 progress_bar.set_postfix_str(postfix_str)

#             if self.scheduler:
#                 self.scheduler.step()

#             num_batches = len(train_loader)
#             avg_total_loss = epoch_total_loss / num_batches
#             avg_loss_str = " | ".join([f"Avg {k.upper()}: {(epoch_loss_components[k]/num_batches):.4f}" for k in epoch_loss_components])
            
#             logging.info(f"Epoch {epoch+1} Summary -> Avg Total Loss: {avg_total_loss:.4f} | {avg_loss_str}")

#             avg_selection_freq = total_selected_counts / total_samples
#             log_message = f"Epoch {epoch+1} Model Selection Freq. -> "
#             for i, model_name in enumerate(MODELS_TO_USE.keys()):
#                 log_message += f"{model_name}: {avg_selection_freq[i]:.2%} | "
#             logging.info(log_message)

#         logging.info(f"Training finished. Saving model to {self.model_save_path}")
#         torch.save(self.model.state_dict(), self.model_save_path)
        
#         csv_path = os.path.join(self.args.output_dir, f"train_selection_log_seed{self.args.seed}.csv")
#         pd.DataFrame(csv_log).to_csv(csv_path, index=False)
#         logging.info(f"Saved selection log to {csv_path}")

    
#     def test(self):
#         logging.info("Setting up test dataset...")
#         if not os.path.exists(self.model_save_path):
#             logging.error(f"Model file not found at {self.model_save_path}. Please train the model first.")
#             return

#         self.model.load_state_dict(torch.load(self.model_save_path))
#         self.model.eval() 
        
#         test_dataset = Stage2Dataset(
#             stage1_output_dir=self.args.stage1_output_dir,
#             seed=self.args.seed,
#             split='test',
#             transform=self.transform
#         )
#         test_loader = DataLoader(
#             test_dataset, 
#             batch_size=self.args.batch_size, 
#             shuffle=False,
#             num_workers=4, 
#             pin_memory=True
#         )
        
#         self.evaluator.reset()
        
#         all_softmax_weights = []
#         total_selected_counts = torch.zeros(self.num_experts, device=self.device)
#         total_samples = 0
#         csv_log = []
        
#         # logging.info("Starting inference on the test set using entropy-based weighting...")
#         # self.test_weights_logger.info(f"\n\n{'='*25} DATASET: {self.args.dataset_name} {'='*25}\n")

#         # with torch.no_grad():
#         #     progress_bar = tqdm(test_loader, desc="Testing")
#         #     for batch_idx, batch in enumerate(progress_bar):
#         #         images, labels, precomputed_logits, _ = batch
#         #         images = images.to(self.device)
#         #         labels = labels.to(self.device)
#         #         precomputed_logits = precomputed_logits.to(self.device)

#         #         raw_gate_weights = self.model(images)
#         #         softmax_gate_weights = F.softmax(raw_gate_weights /10, dim=-1) ### temperature 1
                
#         #         all_softmax_weights.append(softmax_gate_weights.cpu())
                
#         #         # Log the gating network's raw/softmax weights (for analysis)
#         #         log_batch_weights(
#         #             logger=self.test_weights_logger, epoch=0, batch_idx=batch_idx,
#         #             raw_weights=raw_gate_weights / 10, softmax_weights=softmax_gate_weights,
#         #             selection_mode=self.args.selection_mode, top_k=self.args.top_k,
#         #             confidence_threshold=self.args.confidence_threshold, split='Test',
#         #             csv_log=csv_log, labels=labels
#         #         )
                
#         #         # Determine the selected models using the specified mode (e.g., top-k)
#         #         if self.args.selection_mode == 'topk':
#         #             _, topk_indices = torch.topk(softmax_gate_weights, k=self.args.top_k, dim=1)
#         #             selected_mask = torch.zeros_like(softmax_gate_weights).scatter_(1, topk_indices, 1)
#         #         else: # 'confidence'
#         #             selected_mask = (softmax_gate_weights >= self.args.confidence_threshold).float()

#         #         total_selected_counts += selected_mask.sum(dim=0)
#         #         total_samples += images.shape[0]

#         class_selections_analysis = defaultdict(list)
#         model_names = list(MODELS_TO_USE.keys())
#         # <<< -------------------------------------------- >>>
        
#         logging.info("Starting inference on the test set using entropy-based weighting...")
#         self.test_weights_logger.info(f"\n\n{'='*25} DATASET: {self.args.dataset_name} {'='*25}\n")

#         with torch.no_grad():
#             progress_bar = tqdm(test_loader, desc="Testing")
#             for batch_idx, batch in enumerate(progress_bar):
#                 images, labels, precomputed_logits, _ = batch
#                 images = images.to(self.device)
#                 labels = labels.to(self.device)
#                 precomputed_logits = precomputed_logits.to(self.device)

#                 raw_gate_weights = self.model(images)
#                 softmax_gate_weights = F.softmax(raw_gate_weights /10, dim=-1) ### temperature 1
                
#                 all_softmax_weights.append(softmax_gate_weights.cpu())
                
#                 log_batch_weights(
#                     logger=self.test_weights_logger, epoch=0, batch_idx=batch_idx,
#                     raw_weights=raw_gate_weights / 10, softmax_weights=softmax_gate_weights,
#                     selection_mode=self.args.selection_mode, top_k=self.args.top_k,
#                     confidence_threshold=self.args.confidence_threshold, split='Test',
#                     csv_log=csv_log, labels=labels
#                 )
                
#                 if self.args.selection_mode == 'topk':
#                     _, topk_indices = torch.topk(softmax_gate_weights, k=self.args.top_k, dim=1)
#                     selected_mask = torch.zeros_like(softmax_gate_weights).scatter_(1, topk_indices, 1)
#                 else: # 'confidence'
#                     selected_mask = (softmax_gate_weights >= self.args.confidence_threshold).float()

#                 for i in range(images.shape[0]):
#                     label = labels[i].item()
#                     sample_mask = selected_mask[i]
                    
#                     selected_models_for_sample = frozenset(
#                         model_names[j] for j, is_selected in enumerate(sample_mask) if is_selected > 0
#                     )
                    
#                     class_selections_analysis[label].append(selected_models_for_sample)

#                 total_selected_counts += selected_mask.sum(dim=0)
#                 total_samples += images.shape[0]

#                 ######################
#                 normalized_expert_probs = F.softmax(precomputed_logits /2, dim=-1) # Shape: (N, num_models, C)  ### temperature 2

#                 # H(p) = - sum(p * log(p))
#                 entropy_per_expert = -torch.sum(
#                     normalized_expert_probs * torch.log(normalized_expert_probs + 1e-9),
#                     dim=-1 # Calculate entropy over the class dimension C
#                 ) # Shape: (N, num_models)

#                 entropies_of_selected_experts = entropy_per_expert * selected_mask

#                 sum_of_entropies = entropies_of_selected_experts.sum(dim=1, keepdim=True)

                
#                 sum_of_entropies[sum_of_entropies == 0] = 1.0

#                 # weight = H_m / sum(H_m')
#                 final_ensemble_weights = (entropies_of_selected_experts / sum_of_entropies).unsqueeze(-1) # Shape: (N, num_models, 1)

#                 # p_y^k(x) = sum(w_m * prob_m)
#                 final_ensemble_probs = (normalized_expert_probs * final_ensemble_weights).sum(dim=1) # Shape: (N, C)

#                 # Convert final probabilities back to logits for the CrossEntropyLoss-based evaluator.
#                 final_logits = torch.log(final_ensemble_probs + 1e-9)


                
#                 self.evaluator.process(final_logits, labels)
        
#         logging.info("--- Test Set Model Selection Statistics ---")
#         avg_selection_freq = total_selected_counts / total_samples
#         log_message = f"Overall Model Selection Freq. on Test Set -> "
#         for i, model_name in enumerate(MODELS_TO_USE.keys()):
#             log_message += f"{model_name}: {avg_selection_freq[i]:.2%} | "
#         logging.info(log_message)

#         final_weights_tensor = torch.cat(all_softmax_weights, dim=0)
        
#         dataset_name = self.args.dataset_name
#         weights_save_path = os.path.join(self.args.output_dir, f"{dataset_name}_weights_seed{self.args.seed}.pt")
        
#         logging.info(f"Saving all {final_weights_tensor.shape[0]} test sample gating weights to: {weights_save_path}")
#         torch.save(final_weights_tensor, weights_save_path)
        
#         csv_path = os.path.join(self.args.output_dir, f"test_selection_log_{self.args.dataset_name}_seed{self.args.seed}.csv")
#         pd.DataFrame(csv_log).to_csv(csv_path, index=False)
#         logging.info(f"Saved test selection log to {csv_path}")

        
#         logging.info("\n" + "="*30 + " 클래스 내 선택 분석 (INTRA-CLASS SELECTION ANALYSIS) " + "="*30)
#         for label, selections in sorted(class_selections_analysis.items()):
#             num_samples_in_class = len(selections)
#             combination_counts = Counter(selections)
#             num_unique_combinations = len(combination_counts)

#             if num_unique_combinations > 1:
#                 logging.info(f"\n[CLASS {label}]은(는) {num_samples_in_class}개의 이미지에 걸쳐 {num_unique_combinations}개의 다른 모델 조합을 가졌습니다:")
#                 for combo_frozenset, count in combination_counts.items():
#                     combo_str = " + ".join(sorted(list(combo_frozenset))) if combo_frozenset else "None"
#                     logging.info(f"  - 조합 [{combo_str}] (이)가 {count}번 선택되었습니다.")
#             else:
#                 combo_str = " + ".join(sorted(list(selections[0]))) if selections and selections[0] else "None"
#                 logging.info(f"\n[CLASS {label}] - 모든 {num_samples_in_class}개의 이미지가 동일한 조합을 사용했습니다: [{combo_str}]")
#         logging.info("="*92 + "\n")
#         self.evaluator.evaluate()

# def main():
#     parser = argparse.ArgumentParser(description="Stage 2: Train and Evaluate Student Gating Model")
#     parser.add_argument('--stage1_output_dir', type=str, required=True, help="Path to Stage 1 output directory containing pre-computed data.")
#     parser.add_argument('--output_dir', type=str, default='./output/stage2_results', help='Directory to save Stage 2 models and logs.')
#     parser.add_argument('--seed', type=int, default=32, help="Seed used in Stage 1 for loading data.")
    
#     parser.add_argument('--train', action='store_true', help='Run training.')
#     parser.add_argument('--eval_only', action='store_true', help='Run evaluation only on a trained model.')
    
#     parser.add_argument('--dataset_name', type=str, default='default_dataset', help='Name of the dataset for saving weights file.')

#     parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
#     parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate for the student model.')
#     parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training and testing.')
    
#     parser.add_argument('--scheduler', type=str, default='none', choices=['none', 'cosine', 'step'],
#                         help="Type of learning rate scheduler to use.")

#     parser.add_argument('--selection_mode', type=str, default='topk', choices=['confidence', 'topk'],
#                         help="Model selection strategy. 'confidence' uses a threshold, 'topk' selects the top k models.")
#     parser.add_argument('--top_k', type=int, default=10, help="Value of 'k' for top-k selection mode.")
#     parser.add_argument('--confidence_threshold', type=float, default=0.05, help='Threshold for confidence-based model selection.')

#     parser.add_argument('--learnable_logit', action='store_true',
#                         help='Use learnable temperatures for each expert logit instead of a fixed one.')

    
#     parser.add_argument('--loss_type', type=str, default='CE',
#                         choices=['CE', 'CE_LOAD', 'CE_SPARSITY', 'CE_LOAD_SPARSITY'],
#                         help="Type of loss to use.")
#     parser.add_argument('--lambda_load', type=float, default=0.01, help='Weight for Load Balancing Loss.')
#     parser.add_argument('--lambda_sparsity', type=float, default=0.02, help='Weight for Sparsity Regularization Loss.')
    
#     args = parser.parse_args()

#     if not args.train and not args.eval_only:
#         print("Error: You must specify either --train or --eval_only mode.")
#         parser.print_help()
#         return

#     trainer = Stage2Trainer(args)
    
#     if args.train:
#         trainer.train()
    
#     if args.train and not args.eval_only:
#         print("\nTraining finished. Automatically running evaluation on ImageNet test set.")
#         trainer.args.stage1_output_dir = f"output/evaluation/TuneEn/En_ep5_batch128_16shots/imagenet/seed{args.seed}"
#         trainer.args.dataset_name = "ImageNet"
#         trainer.test()

#     elif args.eval_only:
#         trainer.test()

# if __name__ == "__main__":
#     main()


import os
import argparse
import logging
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR 
from tqdm import tqdm
import numpy as np
import pandas as pd

import timm
from PIL import Image, ImageFile
from collections import OrderedDict, defaultdict
from sklearn.metrics import f1_score
from evaluator import ClassificationEvaluator
from utils_2 import OneLayerViT, SparseWeightGenerator, MakeWeights
from collections import defaultdict, Counter




class Stage2Dataset(Dataset):
    def __init__(self, stage1_output_dir, seed, split, transform=None):
        self.transform = transform
        self.split = split
        
        # ref_file = f"{split}_set_RN50_seed{seed}.pt"
        ref_file = f"{split}_set_ViT-B-16_seed{seed}.pt"  ## seed에 있는 image 사용하기 위한 ref
        ref_path = os.path.join(stage1_output_dir, ref_file)
        if not os.path.exists(ref_path):
            raise FileNotFoundError(f"Reference data file not found at: {ref_path}")
        
        logging.info(f"Loading image paths and labels from: {ref_path}") # ref model에서 image_path와 label 읽어오기 (동일한 seed에 해당하는 16-shot image)
        ref_data = torch.load(ref_path, map_location='cpu')
        self.image_paths = ref_data['image_paths']
        self.labels = ref_data['labels']
        
        # 여러 모델들의 logit 불러오기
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
            all_logits.append(model_data['logits'].float().unsqueeze(1))  # logit (N,C) -> (N,1,C)로 바꾸고 list에 저장
        
        self.precomputed_logits = torch.cat(all_logits, dim=1)  # (N, num_models, C) 형태로 stack  N: batch size, C: num class
        logging.info(f"Stacked pre-computed logits shape: {self.precomputed_logits.shape}")

        if split == 'train':
            soft_label_file = f"soft_labels_train_gate-sample_aware_seed{seed}.pt"
            soft_label_path = os.path.join(stage1_output_dir, soft_label_file)
            # if not os.path.exists(soft_label_path):
            #     raise FileNotFoundError(f"Teacher soft labels not found at: {soft_label_path}")
                
            logging.info(f"Loading teacher soft labels from: {soft_label_path}")
            loaded_soft_labels = torch.load(soft_label_path, map_location='cpu')  # loaded_soft_labels: 리스트 형태의 soft label들 
            self.soft_labels = torch.stack([x[0] for x in loaded_soft_labels]).float() # -> 첫번째 원소만 추출하여 stack
            logging.info(f"Loaded teacher soft labels shape: {self.soft_labels.shape}")
            assert len(self.image_paths) == len(self.soft_labels), "Mismatch between images and soft labels count."
            
        assert len(self.image_paths) == len(self.precomputed_logits), "Mismatch between images and logits count."
            
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        logits = self.precomputed_logits[idx]
        
        
        if self.split == 'train':
            soft_label = self.soft_labels[idx] 
            return image, label, logits, soft_label
        else:
            return image, label, logits, path


class CombinedLoss(nn.Module):
    # --- [수정됨] ---
    def __init__(self, loss_type, lambda_load, lambda_sparsity, lambda_bce_selection, selection_mode, top_k, confidence_threshold=0.0):
        super().__init__()
        self.loss_type = loss_type.upper()
        self.lambda_load = lambda_load
        self.lambda_sparsity = lambda_sparsity
        self.lambda_bce_selection = lambda_bce_selection  # <-- 추가
        
        self.selection_mode = selection_mode
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold
        
        self.ce_loss_fn = nn.CrossEntropyLoss()
        self.bce_loss_fn = nn.BCEWithLogitsLoss()  # <-- 추가

        log_msg = (
            f"CombinedLoss Initialized -> Type: {self.loss_type}, "
            f"Load : {self.lambda_load if 'LOAD' in self.loss_type else 'N/A'}, "
            f"Sparsity : {self.lambda_sparsity if 'SPARSITY' in self.loss_type else 'N/A'}, "
            f"BCE_Selection: {self.lambda_bce_selection if self.lambda_bce_selection > 0 else 'N/A'}, "  # <-- 추가
            f"Selection: {self.selection_mode.upper()}"
        )
        if self.selection_mode == 'topk':
            log_msg += f" (k={self.top_k})"
        else:
            log_msg += f" (threshold={self.confidence_threshold})"
        logging.info(log_msg)
    # --- [수정 완료] ---

    def forward(self, raw_gate_weights, precomputed_logits_batch, ground_truth_labels):
        
        softmax_gate_weights = F.softmax(raw_gate_weights, dim=-1)

        if self.selection_mode == 'topk':
            _, topk_indices = torch.topk(softmax_gate_weights, k=self.top_k, dim=1)
            selected_mask = torch.zeros_like(softmax_gate_weights).scatter_(1, topk_indices, 1)
        else:  # 'confidence' mode
            selected_mask = (softmax_gate_weights >= self.confidence_threshold).float()

        # import pdb; pdb.set_trace()

        # selected_gate_weights_2d = raw_gate_weights[selected_mask]
        # selected_gate_weights_2d = F.softmax(selected_gate_weights_2d, dim=-1)
        selected_gate_weights_2d = softmax_gate_weights * selected_mask

        sum_selected_weights = selected_gate_weights_2d.sum(dim=1, keepdim=True) + 1e-8
        normalized_selected_weights_2d = selected_gate_weights_2d / sum_selected_weights
        final_gate_weights = normalized_selected_weights_2d.unsqueeze(-1)  # (N, num_models, 1)

        normalized_expert_probs = F.softmax(precomputed_logits_batch, dim=-1)  ### logit normalized
        # import pdb;
        # pdb.set_trace()
        
        final_ensemble_probs = (normalized_expert_probs * final_gate_weights).sum(dim=1)
        final_ensemble_logits = torch.log(final_ensemble_probs + 1e-9)

        ce_loss = self.ce_loss_fn(final_ensemble_probs, ground_truth_labels)
        # import pdb; pdb.set_trace()
        # ce_loss = -(ground_truth_labels * final_ensemble_logits).mean()
        total_loss = ce_loss
        loss_components = {'ce': ce_loss}

        if 'LOAD' in self.loss_type:
            importance_per_expert = torch.mean(softmax_gate_weights, dim=0)
            load_balancing_loss = torch.sum(importance_per_expert**2) * softmax_gate_weights.shape[1]
            total_loss += self.lambda_load * load_balancing_loss
            loss_components['load'] = load_balancing_loss

        if 'SPARSITY' in self.loss_type:
            entropy_per_sample_for_sparsity = -torch.sum(softmax_gate_weights * torch.log(softmax_gate_weights + 1e-8), dim=1)
            sparsity_loss = torch.mean(entropy_per_sample_for_sparsity)
            total_loss += self.lambda_sparsity * sparsity_loss
            loss_components['sparsity'] = sparsity_loss
        
        # --- [수정됨] ---
        # 제안하신 쏠림 방지용 Binary CE Loss
        if self.lambda_bce_selection > 0:
            # 타겟: 모든 모델이 선택되도록(1.0) 장려
            bce_targets = torch.ones_like(raw_gate_weights)
            
            # BCEWithLogitsLoss 계산 (raw_gate_weights와 1.0 타겟)
            bce_selection_loss = self.bce_loss_fn(raw_gate_weights, bce_targets)
            
            total_loss += self.lambda_bce_selection * bce_selection_loss
            loss_components['bce_select'] = bce_selection_loss
        # --- [수정 완료] ---
            
        return total_loss, loss_components, selected_mask


def log_batch_weights(logger, epoch, batch_idx, raw_weights, softmax_weights, selection_mode, top_k, confidence_threshold, split='Train', csv_log=None, labels=None):
    """Logs the weights for all samples in a batch to a dedicated file and optionally collects them for CSV."""
    header = f"--- {split} | Epoch {epoch + 1}, Batch {batch_idx + 1} ---"
    logger.info(header)

    batch_size = raw_weights.shape[0]
    model_names = list(MODELS_TO_USE.keys())
    
    if selection_mode == 'topk':
        selection_criteria_str = f"Top-K (k={top_k})"
    else:
        selection_criteria_str = f"Conf > {confidence_threshold}"

    raw_w_width = len(model_names) * 10
    smax_w_width = len(model_names) * 10

    log_header = (
        f"{'Sample':>6} | "
        f"{'Raw weights':<{raw_w_width}} | "
        f"{'Softmax Weights':<{smax_w_width}} | "
        f"Selected Models ({selection_criteria_str})"
    )
    logger.info("-" * (len(log_header) + 5))
    logger.info(log_header)
    logger.info("-" * (len(log_header) + 5))

    for i in range(batch_size):
        raw_w = raw_weights[i].detach().cpu().numpy()
        softmax_w = softmax_weights[i].detach().cpu().numpy()
        
        if selection_mode == 'topk':
            selected_indices = np.argsort(softmax_w)[-top_k:]
            selected_models = [model_names[j] for j in selected_indices]
        else: # 'confidence'
            selected_models = [model_names[j] for j, w in enumerate(softmax_w) if w >= confidence_threshold]

        selected_str = ", ".join(selected_models) if selected_models else "None"
        raw_w_str = ' '.join([f'{x:8.4f}' for x in raw_w])
        softmax_w_str = ' '.join([f'{x:8.4f}' for x in softmax_w])
        
        log_line = f"{i:>6} | [{raw_w_str:<{raw_w_width-2}}] | [{softmax_w_str:<{smax_w_width-2}}] | {selected_str}"
        logger.info(log_line)

        if csv_log is not None and labels is not None:
            label_val = labels[i].item() if isinstance(labels[i], torch.Tensor) else labels[i]
            csv_log.append({
                "epoch": epoch + 1,
                "batch_idx": batch_idx + 1,
                "sample_idx": i,
                "label": label_val,
                "selected_models": "+".join(sorted(selected_models)) # Sort for consistency
            })

    logger.info("=" * (len(log_header) + 5) + "\n")


MODELS_TO_USE = OrderedDict({
    
   


    
    "RN50":      {"type": "clip", "id": "RN50"},
    "RN101":     {"type": "clip", "id": "RN101"},
    "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
    "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    # "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
    
    "RN50-cc12m":               {"type": "open_clip", "id": ("RN50", "cc12m")},
    # "RN101-yfcc15m":            {"type": "open_clip", "id": ("RN101", "yfcc15m")},
    "RN101-quickgelu-openai":   {"type": "open_clip", "id": ("RN101-quickgelu", "openai")},
    # "RN101-quickgelu-yfcc15m":  {"type": "open_clip", "id": ("RN101-quickgelu", "yfcc15m")},
    "RN50x4-openai":            {"type": "open_clip", "id": ("RN50x4", "openai")},
    "RN50x64-openai":           {"type": "open_clip", "id": ("RN50x64", "openai")},

    # ViT-B-32 계열
    "ViT-B-32-laion2b_e16":               {"type": "open_clip", "id": ("ViT-B-32", "laion2b_e16")},
    "ViT-B-32-datacomp_xl":               {"type": "open_clip", "id": ("ViT-B-32", "datacomp_xl_s13b_b90k")},
    # "ViT-B-32-commonpool_m":              {"type": "open_clip", "id": ("ViT-B-32", "commonpool_m_clip_s128m_b4k")},
    "ViT-B-32-256-datacomp_s34b":         {"type": "open_clip", "id": ("ViT-B-32-256", "datacomp_s34b_b86k")},
    "ViT-B-32-quickgelu-laion400m":       {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "laion400m_e31")},
    "ViT-B-32-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "metaclip_fullcc")},

    # ViT-B-16 계열
    "ViT-B-16-laion2b":                   {"type": "open_clip", "id": ("ViT-B-16", "laion2b_s34b_b88k")},
    "ViT-B-16-datacomp_l":                {"type": "open_clip", "id": ("ViT-B-16", "datacomp_l_s1b_b8k")},
    "ViT-B-16-commonpool_l":              {"type": "open_clip", "id": ("ViT-B-16", "commonpool_l_laion_s1b_b8k")},
    "ViT-B-16-dfn2b":                     {"type": "open_clip", "id": ("ViT-B-16", "dfn2b")},
    "ViT-B-16-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-16-quickgelu", "metaclip_fullcc")},
    "ViT-B-16-plus-240-laion400m":        {"type": "open_clip", "id": ("ViT-B-16-plus-240", "laion400m_e31")},
    
   
    
    # # ViT-L-14 계열
   
    
    # # 기타 아키텍처
    "roberta-ViT-B-32-laion2b":           {"type": "open_clip", "id": ("roberta-ViT-B-32", "laion2b_s12b_b32k")},
    "xlm-roberta-base-ViT-B-32-laion5b":  {"type": "open_clip", "id": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k")},
    "convnext_base_w-laion2b":            {"type": "open_clip", "id": ("convnext_base_w", "laion2b_s13b_b82k")},
    "convnext_base_w_320-laion_aesthetic":{"type": "open_clip", "id": ("convnext_base_w_320", "laion_aesthetic_s13b_b82k")},
    
    
    # # CoCa 모델
    "coca_ViT-B-32-laion2b":              {"type": "open_clip", "id": ("coca_ViT-B-32", "laion2b_s13b_b90k")},
    
    # # EVA 모델
    "EVA02-B-16-merged2b":                {"type": "open_clip", "id": ("EVA02-B-16", "merged2b_s8b_b131k")},

     "ViT-L-14-openai-336":                {"type": "open_clip", "id": ("ViT-L-14-336", "openai")},
    "ViT-L-14-laion400m":                 {"type": "open_clip", "id": ("ViT-L-14", "laion400m_e31")},
    "ViT-L-14-datacomp_xl":               {"type": "open_clip", "id": ("ViT-L-14", "datacomp_xl_s13b_b90k")}, ###
    "ViT-L-14-commonpool_xl":             {"type": "open_clip", "id": ("ViT-L-14", "commonpool_xl_clip_s13b_b90k")},
    "ViT-L-14-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "metaclip_fullcc")},
    "ViT-L-14-quickgelu-dfn2b":           {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "dfn2b")},
    # "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"},
    "convnext_large_d-laion2b_augreg":    {"type": "open_clip", "id": ("convnext_large_d", "laion2b_s26b_b102k_augreg")},
    "convnext_large_d_320-laion2b_ft":    {"type": "open_clip", "id": ("convnext_large_d_320", "laion2b_s29b_b131k_ft")},
    "EVA02-L-14-336-merged2b":            {"type": "open_clip", "id": ("EVA02-L-14-336", "merged2b_s6b_b61k")},


})



class Stage2Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(args.output_dir, exist_ok=True)
        
        log_file = os.path.join(args.output_dir, f"stage2_run_seed{args.seed}.log")
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.FileHandler(log_file, mode='w'), logging.StreamHandler()]
        )
        
        self.train_weights_logger = self.setup_weights_logger('train_weights_logger', f"stage2_train_weights_seed{args.seed}.txt", mode='w')
        self.test_weights_logger = self.setup_weights_logger('test_weights_logger', f"stage2_test_weights_seed{args.seed}.txt", mode='w')

        logging.info(f"Stage 2 training started with args: {args}")
        
        self.num_experts = len(MODELS_TO_USE)
        self.model = MakeWeights(num_experts=self.num_experts).to(self.device)

        data_config = timm.data.resolve_data_config({}, model=self.model.feature_extractor)
        self.transform = timm.data.create_transform(**data_config)

        self.optimizer = AdamW(self.model.parameters(), lr=args.lr)
        
        self.scheduler = None
        if args.scheduler == 'cosine':
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=args.epochs)
            logging.info("Using CosineAnnealingLR scheduler.")
        elif args.scheduler == 'step':
            self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.1) ###
            logging.info("Using StepLR scheduler.")
        
        # --- [수정됨] ---
        self.criterion = CombinedLoss(
            loss_type=args.loss_type, 
            lambda_load=args.lambda_load, 
            lambda_sparsity=args.lambda_sparsity,
            lambda_bce_selection=args.lambda_bce_selection,  # <-- 추가
            selection_mode=args.selection_mode,
            top_k=args.top_k,
            confidence_threshold=args.confidence_threshold
        ).to(self.device)
        # --- [수정 완료] ---

        self.evaluator = ClassificationEvaluator()
        self.model_save_path = os.path.join(self.args.output_dir, f"stage2_student_model_seed{self.args.seed}.pt")
        self.summary_file_path = os.path.join(self.args.output_dir, f"temp_accuracy_summary_seed{self.args.seed}.txt")

    def setup_weights_logger(self, logger_name, file_name, mode='w'):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False  

        if logger.hasHandlers():
            logger.handlers.clear()
            
        log_file_path = os.path.join(self.args.output_dir, file_name)
        file_handler = logging.FileHandler(log_file_path, mode=mode)
        file_handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(file_handler)
        return logger

    def train(self):
        csv_log = []
        logging.info("Setting up training dataset...")
        train_dataset = Stage2Dataset(
            stage1_output_dir=self.args.stage1_output_dir,
            seed=self.args.seed,
            split='train',
            transform=self.transform
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.args.batch_size, shuffle=True, 
            num_workers=4, pin_memory=True
        )

        logging.info("Starting training loop...")
        for epoch in range(self.args.epochs):
            self.model.train()
            
            epoch_total_loss = 0
            epoch_loss_components = defaultdict(float)
            total_selected_counts = torch.zeros(self.num_experts, device=self.device)
            total_samples = 0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}")
            for batch_idx, batch in enumerate(progress_bar):
                images, labels, logits, soft_labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits = logits.to(self.device)

                self.optimizer.zero_grad()
                raw_gate_weights = self.model(images)
                
                # raw_gate_weights (N, num_models)가 criterion으로 전달됨
                total_loss, loss_components, selected_mask = self.criterion(raw_gate_weights /10, logits /2, labels)  ### temperature 1, temperature 2
                
                total_loss.backward()
                self.optimizer.step()

                softmax_weights = F.softmax(raw_gate_weights /10, dim=-1) ## log 기록을 위한 softmax ### temperature 1
                
                log_batch_weights(
                    logger=self.train_weights_logger,
                    epoch=epoch,
                    batch_idx=batch_idx,
                    raw_weights=raw_gate_weights,
                    softmax_weights=softmax_weights,
                    selection_mode=self.args.selection_mode,
                    top_k=self.args.top_k,
                    confidence_threshold=self.args.confidence_threshold,
                    split='Train',
                    csv_log=csv_log,
                    labels=labels
                )

                epoch_total_loss += total_loss.item()
                for key, value in loss_components.items():
                    epoch_loss_components[key] += value.item()
                
                total_selected_counts += selected_mask.sum(dim=0)
                total_samples += images.shape[0]
                
                current_lr = self.optimizer.param_groups[0]['lr']
                postfix_str = f"LR: {current_lr:.1e} | Loss: {total_loss.item():.4f} | " + " | ".join([f"{k.upper()}: {v.item():.4f}" for k, v in loss_components.items()])
                progress_bar.set_postfix_str(postfix_str)

            if self.scheduler:
                self.scheduler.step()

            num_batches = len(train_loader)
            avg_total_loss = epoch_total_loss / num_batches
            avg_loss_str = " | ".join([f"Avg {k.upper()}: {(epoch_loss_components[k]/num_batches):.4f}" for k in epoch_loss_components])
            
            logging.info(f"Epoch {epoch+1} Summary -> Avg Total Loss: {avg_total_loss:.4f} | {avg_loss_str}")

            avg_selection_freq = total_selected_counts / total_samples
            log_message = f"Epoch {epoch+1} Model Selection Freq. -> "
            for i, model_name in enumerate(MODELS_TO_USE.keys()):
                log_message += f"{model_name}: {avg_selection_freq[i]:.2%} | "
            logging.info(log_message)

        logging.info(f"Training finished. Saving model to {self.model_save_path}")
        torch.save(self.model.state_dict(), self.model_save_path)
        
        csv_path = os.path.join(self.args.output_dir, f"train_selection_log_seed{self.args.seed}.csv")
        pd.DataFrame(csv_log).to_csv(csv_path, index=False)
        logging.info(f"Saved selection log to {csv_path}")

    
    def test(self):
        logging.info("Setting up test dataset...")
        if not os.path.exists(self.model_save_path):
            logging.error(f"Model file not found at {self.model_save_path}. Please train the model first.")
            return

        self.model.load_state_dict(torch.load(self.model_save_path))
        self.model.eval() 
        
        test_dataset = Stage2Dataset(
            stage1_output_dir=self.args.stage1_output_dir,
            seed=self.args.seed,
            split='test',
            transform=self.transform
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=self.args.batch_size, 
            shuffle=False,
            num_workers=4, 
            pin_memory=True
        )
        
        self.evaluator.reset()
        
        all_softmax_weights = []
        total_selected_counts = torch.zeros(self.num_experts, device=self.device)
        total_samples = 0
        csv_log = []
        
        # ... (기존 test 로깅 부분은 수정 없음) ...

        class_selections_analysis = defaultdict(list)
        model_names = list(MODELS_TO_USE.keys())
        # <<< -------------------------------------------- >>>
        
        logging.info("Starting inference on the test set using entropy-based weighting...")
        self.test_weights_logger.info(f"\n\n{'='*25} DATASET: {self.args.dataset_name} {'='*25}\n")

        with torch.no_grad():
            progress_bar = tqdm(test_loader, desc="Testing")
            for batch_idx, batch in enumerate(progress_bar):
                images, labels, precomputed_logits, _ = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
                precomputed_logits = precomputed_logits.to(self.device)

                raw_gate_weights = self.model(images)
                softmax_gate_weights = F.softmax(raw_gate_weights /10, dim=-1) ### temperature 1
                
                all_softmax_weights.append(softmax_gate_weights.cpu())
                
                log_batch_weights(
                    logger=self.test_weights_logger, epoch=0, batch_idx=batch_idx,
                    raw_weights=raw_gate_weights / 10, softmax_weights=softmax_gate_weights,
                    selection_mode=self.args.selection_mode, top_k=self.args.top_k,
                    confidence_threshold=self.args.confidence_threshold, split='Test',
                    csv_log=csv_log, labels=labels
                )
                
                if self.args.selection_mode == 'topk':
                    _, topk_indices = torch.topk(softmax_gate_weights, k=self.args.top_k, dim=1)
                    selected_mask = torch.zeros_like(softmax_gate_weights).scatter_(1, topk_indices, 1)
                else: # 'confidence'
                    selected_mask = (softmax_gate_weights >= self.args.confidence_threshold).float()

                for i in range(images.shape[0]):
                    label = labels[i].item()
                    sample_mask = selected_mask[i]
                    
                    selected_models_for_sample = frozenset(
                        model_names[j] for j, is_selected in enumerate(sample_mask) if is_selected > 0
                    )
                    
                    class_selections_analysis[label].append(selected_models_for_sample)

                total_selected_counts += selected_mask.sum(dim=0)
                total_samples += images.shape[0]

                ######################
                normalized_expert_probs = F.softmax(precomputed_logits /2, dim=-1) # Shape: (N, num_models, C)  ### temperature 2

                # H(p) = - sum(p * log(p))
                entropy_per_expert = -torch.sum(
                    normalized_expert_probs * torch.log(normalized_expert_probs + 1e-9),
                    dim=-1 # Calculate entropy over the class dimension C
                ) # Shape: (N, num_models)

                entropies_of_selected_experts = entropy_per_expert * selected_mask

                sum_of_entropies = entropies_of_selected_experts.sum(dim=1, keepdim=True)

                
                sum_of_entropies[sum_of_entropies == 0] = 1.0

                # weight = H_m / sum(H_m')
                final_ensemble_weights = (entropies_of_selected_experts / sum_of_entropies).unsqueeze(-1) # Shape: (N, num_models, 1)

                # p_y^k(x) = sum(w_m * prob_m)
                final_ensemble_probs = (normalized_expert_probs * final_ensemble_weights).sum(dim=1) # Shape: (N, C)

                # Convert final probabilities back to logits for the CrossEntropyLoss-based evaluator.
                final_logits = torch.log(final_ensemble_probs + 1e-9)


                
                self.evaluator.process(final_logits, labels)
        
        logging.info("--- Test Set Model Selection Statistics ---")
        avg_selection_freq = total_selected_counts / total_samples
        log_message = f"Overall Model Selection Freq. on Test Set -> "
        for i, model_name in enumerate(MODELS_TO_USE.keys()):
            log_message += f"{model_name}: {avg_selection_freq[i]:.2%} | "
        logging.info(log_message)

        final_weights_tensor = torch.cat(all_softmax_weights, dim=0)
        
        dataset_name = self.args.dataset_name
        weights_save_path = os.path.join(self.args.output_dir, f"{dataset_name}_weights_seed{self.args.seed}.pt")
        
        logging.info(f"Saving all {final_weights_tensor.shape[0]} test sample gating weights to: {weights_save_path}")
        torch.save(final_weights_tensor, weights_save_path)
        
        csv_path = os.path.join(self.args.output_dir, f"test_selection_log_{self.args.dataset_name}_seed{self.args.seed}.csv")
        pd.DataFrame(csv_log).to_csv(csv_path, index=False)
        logging.info(f"Saved test selection log to {csv_path}")

        
        logging.info("\n" + "="*30 + " 클래스 내 선택 분석 (INTRA-CLASS SELECTION ANALYSIS) " + "="*30)
        for label, selections in sorted(class_selections_analysis.items()):
            num_samples_in_class = len(selections)
            combination_counts = Counter(selections)
            num_unique_combinations = len(combination_counts)

            if num_unique_combinations > 1:
                logging.info(f"\n[CLASS {label}]은(는) {num_samples_in_class}개의 이미지에 걸쳐 {num_unique_combinations}개의 다른 모델 조합을 가졌습니다:")
                for combo_frozenset, count in combination_counts.items():
                    combo_str = " + ".join(sorted(list(combo_frozenset))) if combo_frozenset else "None"
                    logging.info(f"  - 조합 [{combo_str}] (이)가 {count}번 선택되었습니다.")
            else:
                combo_str = " + ".join(sorted(list(selections[0]))) if selections and selections[0] else "None"
                logging.info(f"\n[CLASS {label}] - 모든 {num_samples_in_class}개의 이미지가 동일한 조합을 사용했습니다: [{combo_str}]")
        logging.info("="*92 + "\n")
        self.evaluator.evaluate()

def main():
    parser = argparse.ArgumentParser(description="Stage 2: Train and Evaluate Student Gating Model")
    parser.add_argument('--stage1_output_dir', type=str, required=True, help="Path to Stage 1 output directory containing pre-computed data.")
    parser.add_argument('--output_dir', type=str, default='./output/stage2_results', help='Directory to save Stage 2 models and logs.')
    parser.add_argument('--seed', type=int, default=32, help="Seed used in Stage 1 for loading data.")
    
    parser.add_argument('--train', action='store_true', help='Run training.')
    parser.add_argument('--eval_only', action='store_true', help='Run evaluation only on a trained model.')
    
    parser.add_argument('--dataset_name', type=str, default='default_dataset', help='Name of the dataset for saving weights file.')

    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate for the student model.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training and testing.')
    
    parser.add_argument('--scheduler', type=str, default='none', choices=['none', 'cosine', 'step'],
                        help="Type of learning rate scheduler to use.")

    parser.add_argument('--selection_mode', type=str, default='topk', choices=['confidence', 'topk'],
                        help="Model selection strategy. 'confidence' uses a threshold, 'topk' selects the top k models.")
    parser.add_argument('--top_k', type=int, default=10, help="Value of 'k' for top-k selection mode.")
    parser.add_argument('--confidence_threshold', type=float, default=0.05, help='Threshold for confidence-based model selection.')

    parser.add_argument('--learnable_logit', action='store_true',
                        help='Use learnable temperatures for each expert logit instead of a fixed one.')

    
    parser.add_argument('--loss_type', type=str, default='CE',
                        choices=['CE', 'CE_LOAD', 'CE_SPARSITY', 'CE_LOAD_SPARSITY'],
                        help="Type of loss to use.")
    parser.add_argument('--lambda_load', type=float, default=0.01, help='Weight for Load Balancing Loss.')
    parser.add_argument('--lambda_sparsity', type=float, default=0.02, help='Weight for Sparsity Regularization Loss.')
    
    # --- [수정됨] ---
    parser.add_argument('--lambda_bce_selection', type=float, default=0.0, 
                        help='Weight for the proposed BCE Selection Loss (to prevent concentration). Default 0.0 means not used.')
    # --- [수정 완료] ---
    
    args = parser.parse_args()

    if not args.train and not args.eval_only:
        print("Error: You must specify either --train or --eval_only mode.")
        parser.print_help()
        return

    trainer = Stage2Trainer(args)
    
    if args.train:
        trainer.train()
    
    if args.train and not args.eval_only:
        print("\nTraining finished. Automatically running evaluation on ImageNet test set.")
        trainer.args.stage1_output_dir = f"output/evaluation/TuneEn/En_ep5_batch128_16shots/imagenet/seed{args.seed}"
        trainer.args.dataset_name = "ImageNet"
        trainer.test()

    elif args.eval_only:
        trainer.test()

if __name__ == "__main__":
    main()