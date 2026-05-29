import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
import timm
import argparse
import logging
from tqdm import tqdm

from feature_extractor import get_feature_extractor
from dassl.data.datasets import DATASET_REGISTRY
from dassl.config import get_cfg_default
# 필요한 dassl 데이터셋 등록을 위해 import
import datasets.imagenet_a, datasets.imagenet_r, datasets.imagenetv2, datasets.imagenet_sketch

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ▼▼▼ [수정] 클래스 로직 전체 변경 ▼▼▼
class ImageShotPathDataset(Dataset):
    """
    이전 단계에서 생성된 'train_set_..._seed{SEED}.pt' 파일을 직접 읽어
    해당 seed의 16-shot 이미지 목록을 로드하는 데이터셋
    """
    def __init__(self, source_features_dir, seed, transform=None):
        # seed를 이용해 동적으로 파일 경로 생성 (RN50 파일을 기준으로 경로를 가져옴)
        source_file = f"train_set_RN50_seed{seed}.pt"
        source_path = os.path.join(source_features_dir, source_file)
        
        if not os.path.exists(source_path):
            raise FileNotFoundError(f"Source 16-shot file not found at: {source_path}\nPlease check --source_features_dir and --seed.")

        logging.info(f"Loading 16-shot image paths from: {source_path}")
        data = torch.load(source_path, map_location='cpu')
        
        image_paths = data['image_paths']
        labels = data['labels'].tolist() # 텐서를 리스트로 변환
        
        self.samples = list(zip(image_paths, labels))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# dassl 테스트 데이터셋을 위한 래퍼 (변경 없음)
class DatumWrapperDataset(Dataset):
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

def extract_features(args):
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    
    feature_extractor = get_feature_extractor(name=args.feature_extractor).to(device)
    feature_extractor.eval()
    data_config = timm.data.resolve_data_config({}, model=feature_extractor)
    transform = timm.data.create_transform(**data_config)
    logging.info(f"Feature extractor '{args.feature_extractor}' loaded on {device}")
    
    if args.split == 'train':
        # ▼▼▼ [수정] Dataset 생성 시 source_features_dir와 seed 전달 ▼▼▼
        dataset = ImageShotPathDataset(
            source_features_dir=args.source_features_dir,
            seed=args.seed,
            transform=transform
        )
        dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4)
        # ▼▼▼ [수정] 출력 파일명에 seed 포함 ▼▼▼
        output_filename = f"lightweight_features_train_seed{args.seed}.pt"
    else: # 'test'
        cfg = get_cfg_default()
        cfg.DATASET.NAME = args.dataset_name
        cfg.DATASET.ROOT = args.data_root
        dataset_class = DATASET_REGISTRY.get(args.dataset_name)
        dataset_obj = dataset_class(cfg)
        dataset = DatumWrapperDataset(dataset_obj.test, transform=transform)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4)
        output_filename = f"lightweight_features_{args.dataset_name}.pt"
        
    all_features, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Extracting features for {args.split}/{args.dataset_name or f'train_seed{args.seed}'}"):
            images = images.to(device)
            features = feature_extractor(images)
            all_features.append(features.cpu())
            all_labels.append(labels)
            
    final_features = torch.cat(all_features)
    final_labels = torch.cat(all_labels)
    
    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, output_filename)
    torch.save({'features': final_features, 'labels': final_labels}, save_path)
    logging.info(f"Saved lightweight features to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract lightweight features.")
    parser.add_argument('--split', type=str, choices=['train', 'test'], required=True)
    parser.add_argument('--dataset_name', type=str, help="Name of test dataset, required if split is 'test'")
    # ▼▼▼ [수정] --source_features_dir 인자 추가 ▼▼▼
    parser.add_argument('--source_features_dir', type=str, default='../Ensemble_VLM/output/imagenet/TuneEn/En_ep5_batch128_16shots/seed32', help="Directory containing the train_set_..._seed{SEED}.pt files")
    # ▼▼▼ [수정] --seed 인자 추가 ▼▼▼
    parser.add_argument('--seed', type=int, default=14, help="Seed for the 16-shot dataset to process")
    parser.add_argument('--data_root', type=str, default='../../DATA')
    parser.add_argument('--feature_extractor', type=str, default='1_layer_vit_b_16')
    parser.add_argument('--output_dir', type=str, default='./output/lightweight_features')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--gpu_id', type=int, default=0)
    
    args = parser.parse_args()
    if args.split == 'test' and not args.dataset_name:
        parser.error("--dataset_name is required when --split is 'test'")
        
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    extract_features(args)