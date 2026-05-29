# /home/minseo0228/PROJECT/Ensemble_VLM/trainers/utils.py
import torch
import clip
from transformers import AutoModel, AutoProcessor
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from PIL import Image

from trainers.coop import load_clip_to_cpu # design_details를 처리하는 함수

def get_clip_preprocess(n_px):
    """표준 CLIP 전처리 파이프라인을 생성합니다."""
    return Compose([
        Resize(n_px, interpolation=Image.BICUBIC),
        CenterCrop(n_px),
        lambda image: image.convert("RGB"),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])

def load_model_and_preprocess(model_type, model_id, device):
    """
    모델 타입과 ID에 따라 적절한 모델과 전처리기를 로드하는 통합 함수.
    이 프로젝트의 모든 모델 로딩은 이 함수를 통해 이루어집니다.
    """
    model, processor, preprocess = None, None, None

    if model_type == 'clip':
        # 1. 커스텀 로더로 모델 객체를 먼저 생성합니다.
        model = load_clip_to_cpu(backbone_name=model_id).to(device)
        # 2. 생성된 모델에서 해상도를 얻어 전처리기를 만듭니다.
        preprocess = get_clip_preprocess(model.visual.input_resolution)

    elif model_type == 'siglip':
        # SigLIP는 transformers 라이브러리를 통해 로드합니다.
        model = AutoModel.from_pretrained(model_id).to(device)
        processor = AutoProcessor.from_pretrained(model_id)
        preprocess = lambda img: processor(images=img, return_tensors="pt")['pixel_values'].squeeze(0)
    
    else:
        raise ValueError(f"지원되지 않는 모델 타입입니다: {model_type}")

    return model, processor, preprocess