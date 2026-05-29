# /home/minseo0228/PROJECT/Ensemble_VLM/precompute.py
import os
import torch
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
from transformers import AutoModel, AutoProcessor
from collections import defaultdict
import clip
import logging
import time
import numpy as np
import random
import argparse
from tqdm import tqdm

from imagenet_classnames import get_classnames
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from PIL import Image

# <<< 추가된 부분 (1): urllib와 tqdm.auto import >>>
import urllib
from tqdm.auto import tqdm as auto_tqdm

# --- 다운로드 URL 및 모델 정보 ---
CLIP_MODEL_URLS = {
    "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
    "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94aff328/RN101.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
    "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88562cb0b7af39002a9d4ee5/ViT-L-14.pt",
}

SUPPORTED_MODELS = {
    "RN50":      {"type": "clip", "id": "RN50"}, "RN101":     {"type": "clip", "id": "RN101"},
    "ViT-B-32":  {"type": "clip", "id": "ViT-B/32"}, "ViT-B-16":  {"type": "clip", "id": "ViT-B/16"},
    "ViT-L-14":  {"type": "clip", "id": "ViT-L/14"}, "SigLIP-B":  {"type": "siglip", "id": "google/siglip-base-patch16-224"},
    "SigLIP-L":  {"type": "siglip", "id": "google/siglip-large-patch16-384"},
    "SigLIP-SO": {"type": "siglip", "id": "google/siglip-so400m-patch14-384"},
}

PROMPT_TEMPLATES = [
    'itap of a {}.', 'a bad photo of the {}.', 'a origami {}.',
    'a photo of the large {}.', 'a {} in a video game.', 'art of the {}.',
    'a photo of the small {}.',
]

def set_seed(seed):
    # ... (내용 변경 없음)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# <<< 추가된 부분 (2): clip._download를 대체할 다운로드 함수 >>>
def download(url: str, root: str):
    os.makedirs(root, exist_ok=True)
    filename = os.path.basename(url)
    download_target = os.path.join(root, filename)

    if os.path.exists(download_target):
        return download_target

    with urllib.request.urlopen(url) as source, open(download_target, "wb") as output:
        with auto_tqdm(total=int(source.info().get("Content-Length")), ncols=80, unit='iB', unit_scale=True, unit_divisor=1024) as pbar:
            while True:
                buffer = source.read(8192)
                if not buffer:
                    break
                output.write(buffer)
                pbar.update(len(buffer))

    return download_target

def get_clip_preprocess(n_px):
    # ... (내용 변경 없음)
    return Compose([
        Resize(n_px, interpolation=Image.BICUBIC),
        CenterCrop(n_px),
        lambda image: image.convert("RGB"),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

def get_clip_text_features(model, classnames, templates, device):
    # ... (내용 변경 없음)
    with torch.no_grad():
        zeroshot_weights = []
        for template in templates:
            prompts = [template.format(c.replace("_", " ")) for c in classnames]
            tokens = clip.tokenize(prompts).to(device)
            text_features = model.encode_text(tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            zeroshot_weights.append(text_features)
        mean_text_features = torch.stack(zeroshot_weights).mean(dim=0)
        mean_text_features /= mean_text_features.norm(dim=-1, keepdim=True)
    return mean_text_features

def get_transformer_text_features(model, processor, classnames, templates, device):
    # ... (내용 변경 없음)
    with torch.no_grad():
        zeroshot_weights = []
        for template in templates:
            prompts = [template.format(c.replace("_", " ")) for c in classnames]
            inputs = processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            text_features = model.get_text_features(**inputs)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            zeroshot_weights.append(text_features)
        mean_text_features = torch.stack(zeroshot_weights).mean(dim=0)
        mean_text_features /= mean_text_features.norm(dim=-1, keepdim=True)
    return mean_text_features

def generate_fewshot_indices(dataset, num_shots, seed):
    # ... (내용 변경 없음)
    random.seed(seed)
    class_to_indices = defaultdict(list)
    for i, (_, class_idx) in enumerate(dataset.samples):
        class_to_indices[class_idx].append(i)
    fewshot_indices = []
    for class_idx in sorted(class_to_indices.keys()):
        indices = class_to_indices[class_idx]
        random.shuffle(indices)
        fewshot_indices.extend(indices[:num_shots])
    return fewshot_indices

def main(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info(f"Starting pre-computation process with args: {args}")

    CLASSNAMES = get_classnames('openai')
    
    models_to_process = {name: SUPPORTED_MODELS[name] for name in args.model_pool if name in SUPPORTED_MODELS}
    if not models_to_process:
        logging.error("No valid models selected from the model pool.")
        return

    try:
        imagenet_train_path = os.path.join(args.data_root, "imagenet/images/train")
        temp_full_dataset = datasets.ImageFolder(imagenet_train_path)
        fewshot_indices = generate_fewshot_indices(temp_full_dataset, args.num_shots, args.seed)
    except FileNotFoundError:
        logging.error(f"ImageNet training data not found at: {imagenet_train_path}")
        return
        
    for model_name, config in models_to_process.items():
        logging.info("-" * 60)
        logging.info(f"Processing model: {model_name} ({config['id']})")
        
        model_type, model_id = config["type"], config["id"]
        
        model, processor, preprocess = None, None, None
        
        if model_type == 'clip':
            if model_id not in CLIP_MODEL_URLS:
                logging.error(f"URL for CLIP model '{model_id}' not found.")
                continue
            
            url = CLIP_MODEL_URLS[model_id]
            
            # <<< 수정된 부분: clip._download 대신 직접 만든 download 함수 사용 >>>
            clip_cache_path = os.path.expanduser("~/.cache/clip")
            model_path = download(url, clip_cache_path)
            
            try:
                state_dict = torch.load(model_path, map_location="cpu")
            except RuntimeError:
                state_dict = torch.jit.load(model_path, map_location="cpu").eval().state_dict()

            design_details = {"trainer": 'precompute', "vision_depth": 0, "language_depth": 0, "vision_ctx": 0, "language_ctx": 0}
            
            temp_model = clip.build_model(state_dict, design_details)
            model = temp_model.to(args.device)
            preprocess = get_clip_preprocess(model.visual.input_resolution)

        elif model_type == 'siglip':
            model = AutoModel.from_pretrained(model_id).to(args.device)
            processor = AutoProcessor.from_pretrained(model_id)
            preprocess = lambda img: processor(images=img, return_tensors="pt")['pixel_values'].squeeze(0)
        else:
            logging.warning(f"Model type '{model_type}' is not fully implemented. Skipping.")
            continue
            
        model.eval().requires_grad_(False)
        # ... (이하 로직은 모두 동일)
        # ...
        
        full_dataset = datasets.ImageFolder(imagenet_train_path, transform=preprocess)
        dataset = Subset(full_dataset, fewshot_indices)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        logging.info("Pre-calculating text features...")
        if model_type == 'clip':
            text_features = get_clip_text_features(model, CLASSNAMES, PROMPT_TEMPLATES, args.device)
        elif model_type == 'siglip':
            text_features = get_transformer_text_features(model, processor, CLASSNAMES, PROMPT_TEMPLATES, args.device)
        
        all_image_features, all_logits, all_labels = [], [], []
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc=f"Inferencing for {model_name}"):
                images, labels = images.to(args.device), labels.to(args.device)
                
                if model_type == 'clip':
                    image_features = model.encode_image(images)
                else:
                    image_features = model.get_image_features(pixel_values=images)

                image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                
                logit_scale = model.logit_scale.exp() if hasattr(model.logit_scale, 'exp') else model.logit_scale
                logits = logit_scale * (image_features_norm @ text_features.t())
                
                all_image_features.append(image_features.cpu())
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
        
        final_image_features = torch.cat(all_image_features)
        final_logits = torch.cat(all_logits)
        final_labels = torch.cat(all_labels)

        safe_model_name = model_name.replace('/', '_')
        save_path = os.path.join(args.output_dir, f"{safe_model_name}_precomputed.pt")
        
        data_to_save = { 
            'model_name': model_name, 'image_features': final_image_features,
            'logits': final_logits, 'labels': final_labels, 'indices': fewshot_indices
        }
        torch.save(data_to_save, save_path)
        logging.info(f"Precomputed data for {model_name} saved to: {save_path}")

    logging.info("All selected models have been processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute features and logits for specified models.")
    parser.add_argument('--output-dir', type=str, required=True, help='Directory to save the precomputed .pt files.')
    parser.add_argument('--data-root', type=str, default='/home/minseo0228/PROJECT/DATA', help='Root directory.')
    parser.add_argument('--model-pool', type=str, nargs='+', required=True, help=f'List of models to process. Supported: {list(SUPPORTED_MODELS.keys())}')
    parser.add_argument('--num-shots', type=int, default=16, help='Number of shots.')
    parser.add_argument('--seed', type=int, default=1, help='Random seed.')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size.')
    parser.add_argument('--device', type=str, default="cuda", help='Device to use (e.g., "cuda", "cuda:0", "cpu").')

    args = parser.parse_args()
    main(args)