import os
import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from collections import OrderedDict
import numpy as np
import json
from PIL import Image
from tqdm import tqdm

import open_clip
from transformers import AutoModel, AutoProcessor

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.utils import load_checkpoint
from .imagenet_templates import IMAGENET_TEMPLATES_SELECT
from dassl.evaluation import build_evaluator

from .coop import load_clip_to_cpu


# -------------------------------
# Config: Which models to use
# -------------------------------
MODELS_TO_USE = OrderedDict({
    "RN50":      {"type": "clip", "id": "RN50"},
    "RN101":     {"type": "clip", "id": "RN101"},
    # "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"},
    "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"}

    # # RN 계열
    # # "RN50-cc12m":               {"type": "open_clip", "id": ("RN50", "cc12m")},
    # # "RN101-yfcc15m":            {"type": "open_clip", "id": ("RN101", "yfcc15m")},
    # "RN101-quickgelu-openai":   {"type": "open_clip", "id": ("RN101-quickgelu", "openai")},
    # # "RN101-quickgelu-yfcc15m":  {"type": "open_clip", "id": ("RN101-quickgelu", "yfcc15m")},
    # "RN50x4-openai":            {"type": "open_clip", "id": ("RN50x4", "openai")},
    # "RN50x64-openai":           {"type": "open_clip", "id": ("RN50x64", "openai")},

    # # # ViT-B-32 계열
    # "ViT-B-32-laion2b_e16":               {"type": "open_clip", "id": ("ViT-B-32", "laion2b_e16")},
    # "ViT-B-32-datacomp_xl":               {"type": "open_clip", "id": ("ViT-B-32", "datacomp_xl_s13b_b90k")},
    # # "ViT-B-32-commonpool_m":              {"type": "open_clip", "id": ("ViT-B-32", "commonpool_m_clip_s128m_b4k")},
    # "ViT-B-32-256-datacomp_s34b":         {"type": "open_clip", "id": ("ViT-B-32-256", "datacomp_s34b_b86k")},
    # "ViT-B-32-quickgelu-laion400m":       {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "laion400m_e31")},
    # "ViT-B-32-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-32-quickgelu", "metaclip_fullcc")},

    # # # ViT-B-16 계열
    # "ViT-B-16-laion2b":                   {"type": "open_clip", "id": ("ViT-B-16", "laion2b_s34b_b88k")},
    # "ViT-B-16-datacomp_l":                {"type": "open_clip", "id": ("ViT-B-16", "datacomp_l_s1b_b8k")},
    # "ViT-B-16-commonpool_l":              {"type": "open_clip", "id": ("ViT-B-16", "commonpool_l_laion_s1b_b8k")},
    # "ViT-B-16-dfn2b":                     {"type": "open_clip", "id": ("ViT-B-16", "dfn2b")},
    # "ViT-B-16-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-B-16-quickgelu", "metaclip_fullcc")},
    # "ViT-B-16-plus-240-laion400m":        {"type": "open_clip", "id": ("ViT-B-16-plus-240", "laion400m_e31")},
    
    # # ViT-L-14 계열
    # "ViT-L-14-openai-336":                {"type": "open_clip", "id": ("ViT-L-14-336", "openai")},
    # "ViT-L-14-laion400m":                 {"type": "open_clip", "id": ("ViT-L-14", "laion400m_e31")},
    # "ViT-L-14-datacomp_xl":               {"type": "open_clip", "id": ("ViT-L-14", "datacomp_xl_s13b_b90k")}, ### ViT-L-14-datacomp_xl
    # "ViT-L-14-commonpool_xl":             {"type": "open_clip", "id": ("ViT-L-14", "commonpool_xl_clip_s13b_b90k")},
    # "ViT-L-14-quickgelu-metaclip":        {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "metaclip_fullcc")},
    # "ViT-L-14-quickgelu-dfn2b":           {"type": "open_clip", "id": ("ViT-L-14-quickgelu", "dfn2b")},
    
    # # # 기타 아키텍처
    # "roberta-ViT-B-32-laion2b":           {"type": "open_clip", "id": ("roberta-ViT-B-32", "laion2b_s12b_b32k")},
    # "xlm-roberta-base-ViT-B-32-laion5b":  {"type": "open_clip", "id": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k")},
    # "convnext_base_w-laion2b":            {"type": "open_clip", "id": ("convnext_base_w", "laion2b_s13b_b82k")},
    # "convnext_base_w_320-laion_aesthetic":{"type": "open_clip", "id": ("convnext_base_w_320", "laion_aesthetic_s13b_b82k")},
    # "convnext_large_d-laion2b_augreg":    {"type": "open_clip", "id": ("convnext_large_d", "laion2b_s26b_b102k_augreg")},
    # "convnext_large_d_320-laion2b_ft":    {"type": "open_clip", "id": ("convnext_large_d_320", "laion2b_s29b_b131k_ft")},
    
    # # # CoCa 모델
    # "coca_ViT-B-32-laion2b":              {"type": "open_clip", "id": ("coca_ViT-B-32", "laion2b_s13b_b90k")},
    
    # # # EVA 모델
    # "EVA02-B-16-merged2b":                {"type": "open_clip", "id": ("EVA02-B-16", "merged2b_s8b_b131k")},
    # "EVA02-L-14-336-merged2b":            {"type": "open_clip", "id": ("EVA02-L-14-336", "merged2b_s6b_b61k")}
})


# -------------------------------
# Small utility modules
# -------------------------------
class ProjectionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dtype=torch.float32):
        super().__init__()
        if input_dim == output_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(input_dim, output_dim, dtype=dtype)

    def forward(self, x):
        return self.projection(x)


class MLP_Feature_Gate(nn.Module):
    def __init__(self, num_models, input_dim, hidden_dim=1024, dtype=torch.float32):
        super().__init__()
        self.num_models = num_models
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim, dtype=dtype),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1, dtype=dtype)
            ) for _ in range(num_models)
        ])

    def forward(self, features_list):
        gate_scores = []
        for i, features in enumerate(features_list):
            gate_scores.append(self.mlps[i](features))
        gate_scores_cat = torch.cat(gate_scores, dim=1)
        return gate_scores_cat


# -------------------------------
# Model wrapper: one per backbone
# -------------------------------
class ModelWrapper(nn.Module):
    def __init__(self, model_name, model_config, device, precision):
        super().__init__()
        self.model_name = model_name
        self.model_type = model_config['type']
        self.model_id = model_config['id']
        self.device = device
        self.precision = precision
        self.model, self.processor = self._load_model()

        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device)
        self.clip_std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device)

        for param in self.model.parameters():
            param.requires_grad_(False)

    def _load_model(self):
        print(f"Loading {self.model_name} ({self.model_id}) of type '{self.model_type}' on {self.device}...")

        if self.model_type == "clip":
            model = load_clip_to_cpu(backbone_name=self.model_id)
            model.to(self.device)
            return model, None

        if self.model_type == "open_clip":
            # =========================================================================
            # 최종 수정 1: 모든 모델을 FP32로 로드합니다. `autocast`가 나머지를 처리합니다.
            # =========================================================================
            model, _, _ = open_clip.create_model_and_transforms(
                self.model_id[0],
                pretrained=self.model_id[1],
                device=self.device
                # precision="fp16" 인자를 완전히 제거합니다. 기본값은 fp32입니다.
            )
            # 모든 수동 타입 변환(.half(), .float())을 제거합니다.
            return model, open_clip.get_tokenizer(self.model_id[0])

        if self.model_type in ["siglip", "align"]:
            model = AutoModel.from_pretrained(self.model_id).to(self.device)
            processor = AutoProcessor.from_pretrained(self.model_id)
            return model, processor
        
        raise ValueError(f"Unknown model type: {self.model_type}")

    @property
    def dtype(self):
        if hasattr(self.model, 'dtype'):
            return self.model.dtype
        return next(self.model.parameters()).dtype

    # =========================================================================
    # START OF FIX 2: RECOMMENDED FOR ROBUSTNESS
    # =========================================================================
    @torch.no_grad()
    def encode_image(self, image):
        # `autocast` 컨텍스트가 dtype 변환을 자동으로 처리하므로,
        # 여기서는 이미지를 모델에 그대로 전달하기만 하면 됩니다.
        image = image.to(self.device, non_blocking=True)
        
        if self.model_type in ["clip", "open_clip"]:
            return self.model.encode_image(image)
        elif self.model_type in ["siglip", "align"]:
            image_unnorm = image * self.clip_std.view(1, -1, 1, 1) + self.clip_mean.view(1, -1, 1, 1)
            pil_imgs = [Image.fromarray((img.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)) for img in image_unnorm]
            inputs = self.processor(images=pil_imgs, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            return self.model.get_image_features(**inputs)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    # =========================================================================
    # END OF FIX 2
    # =========================================================================

    @torch.no_grad()
    def encode_text(self, prompts):
        if self.model_type == "clip":
            from clip import clip
            tokens = clip.tokenize(prompts).to(self.device)
            return self.model.encode_text(tokens)
        elif self.model_type == "open_clip":
            tokens = self.processor(prompts).to(self.device)
            return self.model.encode_text(tokens)
        elif self.model_type in ["siglip", "align"]:
            inputs = self.processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
            return self.model.get_text_features(**inputs)

    def get_logit_scale(self):
        if hasattr(self.model, 'logit_scale') and self.model.logit_scale is not None:
            return self.model.logit_scale.exp().to(self.device)
        return torch.tensor(1.0, device=self.device)


# -------------------------------
# Prompt templates per dataset
# (The rest of the file remains the same)
# -------------------------------
CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}.",
    "ImageNetSketch": "a photo of a {}.",
    "ImageNetV2": "a photo of a {}.",
    "ImageNetA": "a photo of a {}.",
    "ImageNetR": "a photo of a {}.",
}


# -------------------------------
# CustomCLIP with model-parallel
# -------------------------------
class CustomCLIP(nn.Module):
    def __init__(self, classnames, clip_models, templates, gate_type='sample_aware', downscale=32, agg_device=None):
        super().__init__()
        self.models = nn.ModuleList(clip_models)
        self.templates = templates
        self.num_models = len(self.models)
        self.dtype = self.models[0].dtype
        self.gate_type = gate_type

        if agg_device is None:
            agg_device = self.models[0].device if hasattr(self.models[0], "device") else torch.device("cpu")
        self.agg_device = agg_device

        self.text_features_list = []
        with torch.no_grad():
            for model_wrapper in self.models:
                all_text_features = []
                for template in self.templates:
                    prompts = [template.format(c.replace("_", " ")) for c in classnames]
                    text_features = model_wrapper.encode_text(prompts)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    all_text_features.append(text_features)
                mean_text_features = torch.stack(all_text_features).mean(dim=0)
                mean_text_features = mean_text_features / mean_text_features.norm(dim=-1, keepdim=True)
                self.text_features_list.append(mean_text_features)

        with torch.no_grad():
            self.feature_dims = []
            for m in self.models:
                try:
                    input_size = m.model.visual.image_size 
                    if isinstance(input_size, int):
                        h, w = input_size, input_size
                    else:
                        h, w = input_size
                except AttributeError:
                    h, w = 224, 224
                dummy_image = torch.rand(1, 3, h, w, device=m.device)
                feature_dim = m.encode_image(dummy_image).shape[-1]
                self.feature_dims.append(feature_dim)

        self.learn_module = None
        self.projection_layers = None

        if self.gate_type == 'sample_aware':
            feature_dim_sum = sum(self.feature_dims)
            print(f"Using 'sample_aware' gate. Total feature dimension: {feature_dim_sum}")
            self.learn_module = nn.Sequential(
                nn.Linear(feature_dim_sum, feature_dim_sum // downscale, dtype=self.dtype),
                nn.ReLU(),
                nn.Linear(feature_dim_sum // downscale, self.num_models, dtype=self.dtype)
            )
        elif self.gate_type == 'mlp_feature':
            self.max_feature_dim = max(self.feature_dims)
            print(f"Using 'mlp_feature' gate. Projecting all features to: {self.max_feature_dim}")
            self.projection_layers = nn.ModuleList([
                ProjectionLayer(dim, self.max_feature_dim, dtype=self.dtype) for dim in self.feature_dims
            ])
            self.learn_module = MLP_Feature_Gate(
                num_models=self.num_models,
                input_dim=self.max_feature_dim,
                dtype=self.dtype
            )
        else:
            raise ValueError(f"Unknown gate_type: {self.gate_type}")

        if self.learn_module is not None:
            self.learn_module.to(self.agg_device)
        if self.projection_layers is not None:
            self.projection_layers.to(self.agg_device)

    def forward(self, image):
        image_features_list = []
        with torch.no_grad():
            for wrapper in self.models:
                try:
                    target_size = wrapper.model.visual.image_size
                    h, w = (target_size, target_size) if isinstance(target_size, int) else target_size
                except AttributeError:
                    h, w = 224, 224

                img_dev = image.to(wrapper.device, non_blocking=True)
                if img_dev.shape[-2:] != (h, w):
                    img_dev = F.interpolate(img_dev, size=(h, w), mode='bicubic', align_corners=False)
                feat = wrapper.encode_image(img_dev)
                image_features_list.append(feat)

        gate_dtype = next(self.learn_module.parameters()).dtype
        if self.gate_type == 'sample_aware':
            feat_cat = torch.cat([f.to(self.agg_device, dtype=gate_dtype) for f in image_features_list], dim=1)
            raw_weights = self.learn_module(feat_cat)
        else:
            projected = []
            for proj, feat in zip(self.projection_layers, image_features_list):
                projected.append(proj(feat.to(self.agg_device, dtype=gate_dtype)))
            raw_weights = self.learn_module(projected)

        softmax_weights = torch.softmax(raw_weights, dim=1).unsqueeze(2)

        items_to_ensemble = []
        with torch.no_grad():
            for i, wrapper in enumerate(self.models):
                img_f = image_features_list[i]
                txt_f = self.text_features_list[i].to(img_f.dtype)
                img_norm = img_f / img_f.norm(dim=-1, keepdim=True)
                scale = wrapper.get_logit_scale().to(img_norm.dtype)
                logits = scale * img_norm @ txt_f.t()
                item = torch.softmax(logits, dim=-1) if self.gate_type == 'sample_aware' else logits
                items_to_ensemble.append(item.to(self.agg_device).unsqueeze(1))

        items_cat = torch.cat(items_to_ensemble, dim=1)
        final_output = torch.sum(items_cat * softmax_weights, dim=1)
        return final_output, raw_weights, softmax_weights


# -------------------------------
# Trainer
# (The rest of the file remains the same)
# -------------------------------
@TRAINER_REGISTRY.register()
class TuneEn(TrainerX):
    templates = IMAGENET_TEMPLATES_SELECT

    def model_inference(self, image):
        logits, _, _ = self.model(image)
        return logits

    def check_cfg(self, cfg):
        assert cfg.TRAINER.ENLEARN.PREC in ["fp16", "fp32", "amp"]
        assert cfg.TRAINER.ENLEARN.GATE_TYPE in ['sample_aware', 'mlp_feature']

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        prec = cfg.TRAINER.ENLEARN.PREC
        gate_type = cfg.TRAINER.ENLEARN.GATE_TYPE

        print("Building models from MODELS_TO_USE config...")
        all_devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        if not all_devices:
            all_devices = [self.device]

        model_wrappers = []
        for idx, (name, config) in enumerate(MODELS_TO_USE.items()):
            dev = all_devices[idx % len(all_devices)]
            model_wrapper = ModelWrapper(name, config, dev, prec)
            if prec == "amp":
                model_wrapper.model.float()
            model_wrappers.append(model_wrapper)

        if cfg.DATASET.NAME == "ImageNet":
            self.templates = IMAGENET_TEMPLATES_SELECT
        elif cfg.DATASET.NAME in CUSTOM_TEMPLATES:
            self.templates = [CUSTOM_TEMPLATES[cfg.DATASET.NAME]]
        else:
            self.templates = IMAGENET_TEMPLATES_SELECT
        
        print(f"\nPrompt ensembling (n={len(self.templates)}) for {cfg.DATASET.NAME}")

        print(f"Building custom CLIP with '{gate_type}' gate...")
        self.model = CustomCLIP(
            classnames,
            model_wrappers,
            self.templates,
            gate_type=gate_type,
            downscale=cfg.TRAINER.ENLEARN.DOWNSCALE,
            agg_device=self.device
        )

        if prec == "fp16":
            self.model.learn_module.float()
            if self.model.projection_layers is not None:
                self.model.projection_layers.float()

        print("Turning off gradients for all pre-trained model parameters.")
        params_to_train = list(self.model.learn_module.parameters())
        if self.model.projection_layers is not None:
            params_to_train += list(self.model.projection_layers.parameters())

        enabled_params = {name for name, param in self.model.named_parameters() if param.requires_grad}
        print(f"Parameters to be updated: {enabled_params}")
        print(f"Parameters count: {len(enabled_params)}")

        self.optim = build_optimizer(params_to_train, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)

        self.register_model("learn_module", self.model.learn_module, self.optim, self.sched)
        if self.model.projection_layers is not None:
            self.register_model("projection_layers", self.model.projection_layers, self.optim, self.sched)

        self.scaler = GradScaler() if prec in ["amp", "fp16"] else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Detected {device_count} GPUs. Using MODEL-PARALLEL placement. (No DataParallel)")

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        prec = self.cfg.TRAINER.ENLEARN.PREC

        if prec in ["amp", "fp16"]:
            with autocast():
                output, raw_weights, softmax_weights = self.model(image)
                loss = F.cross_entropy(output, label)
            self.optim.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            output, raw_weights, softmax_weights = self.model(image)
            loss = F.cross_entropy(output, label)
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

        loss_summary = {"loss": loss.item()}

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
            print(f"\n=============== Epoch {self.epoch + 1} End ===============")
            batch_size = raw_weights.shape[0]
            num_to_show = min(5, batch_size)
            random_indices = torch.randperm(batch_size)[:num_to_show]
            print(f"Randomly selected {num_to_show} sample weights from the last batch:")
            model_names = list(MODELS_TO_USE.keys())
            header_names = ", ".join(model_names)
            print("-" * 75)
            print(f"{'Idx':>3} | Raw Weights ({header_names}) | Softmax Weights")
            print("-" * 75)
            for i in random_indices:
                raw_w = raw_weights[i].squeeze().detach().cpu().numpy()
                softmax_w = softmax_weights[i].squeeze().detach().cpu().numpy()
                raw_w_str = ' '.join([f'{x:7.4f}' for x in raw_w])
                softmax_w_str = ' '.join([f'{x:6.4f}' for x in softmax_w])
                print(f"{i:>3} | [{raw_w_str}] | [{softmax_w_str}]")
            print("=" * 75, "\n")

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return input, label

    def parse_batch_test(self, batch):
        input = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return
        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)
        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))
            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            self._models[name].load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def _encode_per_model_on_own_device(self, model_to_run, image):
        image_features_per_model = []
        for wrapper in model_to_run.models:
            try:
                target_size = wrapper.model.visual.image_size
                h, w = (target_size, target_size) if isinstance(target_size, int) else target_size
            except AttributeError:
                h, w = 224, 224
            img_dev = image.to(wrapper.device, non_blocking=True)
            if img_dev.shape[-2:] != (h, w):
                img_dev = F.interpolate(img_dev, size=(h, w), mode='bicubic', align_corners=False)
            image_feature = wrapper.encode_image(img_dev)
            image_features_per_model.append(image_feature)
        return image_features_per_model


    def test(self, split=None):
        self.set_model_mode("eval")
        evaluator = build_evaluator(self.cfg, lab2cname=self.dm.dataset.classnames)
        data_loader = self.test_loader
        print(f"Starting evaluation on the test set...")

        model_to_run = self.model  # no DataParallel
        prec = self.cfg.TRAINER.ENLEARN.PREC

        model_data = {m.model_name: {'features': [], 'logits': []} for m in model_to_run.models}
        all_impaths, all_labels = [], []
        soft_label_data = []

        incorrect_predictions = []

        with torch.no_grad(), autocast(enabled=(prec in ["fp16", "amp"])):
            for batch_idx, batch in enumerate(tqdm(data_loader, desc="Testing")):
                image, label = self.parse_batch_test(batch)

                output, raw_weights, softmax_weights = model_to_run(image)
                evaluator.process(output, label)

                preds = torch.argmax(output, dim=1)
                
                for i in range(label.size(0)):
                    true_label = label[i]
                    pred_label = preds[i]
                    
                    if true_label != pred_label:
                        true_label_name = self.dm.dataset.classnames[true_label.item()]
                        pred_label_name = self.dm.dataset.classnames[pred_label.item()]
                        
                        incorrect_info = {
                            "image_path": batch["impath"][i],
                            "true_label_index": true_label.item(),
                            "true_label_name": true_label_name,
                            "predicted_label_index": pred_label.item(),
                            "predicted_label_name": pred_label_name
                        }
                        incorrect_predictions.append(incorrect_info)

                weights_cpu = softmax_weights.squeeze(2).cpu()
                for w_item, l_item in zip(weights_cpu, label.cpu()):
                    soft_label_data.append((w_item, l_item.item()))

                all_labels.append(label.cpu())
                all_impaths.extend(batch["impath"])

                # extract per-model features/logits
                image_features_per_model = self._encode_per_model_on_own_device(model_to_run, image)

                for i, wrapper in enumerate(model_to_run.models):
                    image_features = image_features_per_model[i]
                    text_features = model_to_run.text_features_list[i].to(image_features.dtype)
                    model_data[wrapper.model_name]['features'].append(image_features.cpu())

                    img_feat_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                    logit_scale = wrapper.get_logit_scale()
                    logits = logit_scale * img_feat_norm @ text_features.t()
                    model_data[wrapper.model_name]['logits'].append(logits.cpu())

                if (batch_idx + 1) == len(data_loader):
                    print(f"\n=============== Last Test Batch Weights ===============")
                    batch_size = raw_weights.shape[0]
                    num_to_show = min(5, batch_size)
                    random_indices = torch.randperm(batch_size)[:num_to_show]
                    print(f"Randomly selected {num_to_show} sample weights from the last test batch:")
                    model_names = list(MODELS_TO_USE.keys())
                    header_names = ", ".join(model_names)
                    print("-" * 75)
                    print(f"{'Idx':>3} | Raw Weights ({header_names}) | Softmax Weights")
                    print("-" * 75)
                    for i in random_indices:
                        raw_w = raw_weights[i].squeeze().detach().cpu().numpy()
                        softmax_w = softmax_weights[i].squeeze().detach().cpu().numpy()
                        raw_w_str = ' '.join([f'{x:7.4f}' for x in raw_w])
                        softmax_w_str = ' '.join([f'{x:6.4f}' for x in softmax_w])
                        print(f"{i:>3} | [{raw_w_str}] | [{softmax_w_str}]")
                    print("=" * 75, "\n")

        results = evaluator.evaluate()
        for k, v in results.items():
            tag = f"{split}/{k}" if split is not None else k
            self.write_scalar(tag, v, self.epoch)
            
        labels_tensor = torch.cat(all_labels, dim=0)
        print("\nSaving extracted test set data into separate files for each model...")
        for model_name, data in model_data.items():
            safe_model_name = model_name.replace('/', '_')
            data_to_save = {
                'model_name': model_name,
                'image_features': torch.cat(data['features'], dim=0),
                'logits': torch.cat(data['logits'], dim=0),
                'labels': labels_tensor,
                'image_paths': all_impaths
            }
            save_path = os.path.join(self.cfg.OUTPUT_DIR, f"test_set_{safe_model_name}_seed{self.cfg.SEED}.pt")
            print(f"Saving data for {model_name} to: {save_path}")
            torch.save(data_to_save, save_path)
        print("Individual model data saved successfully.")

        if incorrect_predictions:
            save_path = os.path.join(self.cfg.OUTPUT_DIR, f"incorrect_predictions_seed{self.cfg.SEED}.json")
            print(f"\nSaving {len(incorrect_predictions)} incorrect prediction details to: {save_path}")
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(incorrect_predictions, f, indent=4, ensure_ascii=False)
            print("Incorrect prediction details saved successfully.")

        return results['accuracy']

    def after_train(self):
        print("\nTraining finished. Starting feature and logit extraction for the FEW-SHOT TRAINING set...")
        train_loader = self.train_loader_x
        if not train_loader:
            print("Train loader not found. Skipping extraction.")
            return

        model_to_run = self.model
        model_to_run.eval()
        prec = self.cfg.TRAINER.ENLEARN.PREC

        model_data = {m.model_name: {'features': [], 'logits': []} for m in model_to_run.models}
        all_impaths, all_labels = [], []
        
        with torch.no_grad(), autocast(enabled=(prec in ["fp16", "amp"])):
            for batch in train_loader:
                image, label = batch["img"].to(self.device), batch["label"].to(self.device)
                all_labels.append(label.cpu())
                all_impaths.extend(batch["impath"])
                image_features_per_model = self._encode_per_model_on_own_device(model_to_run, image)

                for i, wrapper in enumerate(model_to_run.models):
                    image_features = image_features_per_model[i]
                    text_features = model_to_run.text_features_list[i].to(image_features.dtype)
                    model_data[wrapper.model_name]['features'].append(image_features.cpu())
                    img_feat_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                    logit_scale = wrapper.get_logit_scale()
                    logits = logit_scale * img_feat_norm @ text_features.t()
                    model_data[wrapper.model_name]['logits'].append(logits.cpu())

        labels_tensor = torch.cat(all_labels, dim=0)
        print("\nSaving extracted train set data into separate files for each model...")
        for model_name, data in model_data.items():
            safe_model_name = model_name.replace('/', '_')
            data_to_save = {
                'model_name': model_name,
                'image_features': torch.cat(data['features'], dim=0),
                'logits': torch.cat(data['logits'], dim=0),
                'labels': labels_tensor,
                'image_paths': all_impaths
            }
            save_path = os.path.join(self.cfg.OUTPUT_DIR, f"train_set_{safe_model_name}_seed{self.cfg.SEED}.pt")
            print(f"Saving data for {model_name} to: {save_path}")
            torch.save(data_to_save, save_path)
        print("Individual model data saved successfully.")

        print("\nNow generating soft labels (gating weights) for the training set...")
        soft_label_data = []
        
        with torch.no_grad(), autocast(enabled=(prec in ["fp16", "amp"])):
            print("\n--- DEBUG ---")
            print(f"Gate Module (learn_module) dtype: {next(model_to_run.learn_module.parameters()).dtype}")
            if model_to_run.projection_layers:
                print(f"Projection Layers dtype: {next(model_to_run.projection_layers.parameters()).dtype}")
            print("--- END DEBUG ---\n")

            for batch in train_loader:
                image, label = batch["img"].to(self.device), batch["label"]
                _, _, softmax_weights = model_to_run(image)
                weights_cpu = softmax_weights.squeeze(2).cpu()
                for w_item, l_item in zip(weights_cpu, label):
                    soft_label_data.append((w_item, l_item.item()))

        soft_label_filename = f"soft_labels_train_gate-{model_to_run.gate_type}_seed{self.cfg.SEED}.pt"
        save_path = os.path.join(self.cfg.OUTPUT_DIR, soft_label_filename)
        print(f"Saving soft labels for {len(soft_label_data)} samples to: {save_path}")
        torch.save(soft_label_data, save_path)
        print("Soft labels saved successfully.")

        return

