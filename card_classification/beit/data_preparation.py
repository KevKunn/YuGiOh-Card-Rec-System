import os
import json
from pathlib import Path
from typing import Dict, Tuple, List
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import BeitImageProcessor


# Custom Dataset
class YuGiOhCardDataset(Dataset):
    def __init__(
        self,
        image_paths: List[str],
        label2id: Dict[str, int],
        processor: BeitImageProcessor,
        transform=None,
    ):
        self.image_paths = image_paths
        self.label2id = label2id
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        # Get card ID from filename
        card_id = Path(img_path).stem
        label = self.label2id[card_id]

        # Apply augmentations if provided
        if self.transform:
            image = self.transform(image)

        # Process for BEiT model
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs['pixel_values'].squeeze(0)

        return {
            'pixel_values': pixel_values,
            'labels': torch.tensor(label, dtype=torch.long),
            'card_id': card_id
        }


def create_label_mappings(image_dir: str) -> Tuple[Dict[str, int], Dict[int, str], List[str]]:
    """Scan directory and create label mappings"""
    print(f"Scanning {image_dir}...")

    image_paths = sorted(Path(image_dir).glob("*.jpg"))
    image_paths = [str(p) for p in image_paths]

    if not image_paths:
        raise ValueError(f"No .jpg images found in {image_dir}")

    print(f"Found {len(image_paths)} images")

    # Build mappings from card IDs
    card_ids = sorted(set([Path(p).stem for p in image_paths]))
    label2id = {card_id: idx for idx, card_id in enumerate(card_ids)}
    id2label = {idx: card_id for card_id, idx in label2id.items()}

    return label2id, id2label, image_paths


# Augmentations
def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Training augmentations - crop, flip, color jitter, blur"""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.8, 1.0),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.1
        ),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
        ], p=0.3),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """Validation transforms - just resize and center crop"""
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
    ])


def prepare_datasets(
    image_dir: str,
    output_dir: str = "config",
    image_size: int = 224,
    seed: int = 42
) -> Tuple[YuGiOhCardDataset, YuGiOhCardDataset, Dict[str, int], Dict[int, str]]:
    # Uses all cards for both train and val with different augmentations
    label2id, id2label, image_paths = create_label_mappings(image_dir)

    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "label2id.json"), 'w') as f:
        json.dump(label2id, f, indent=2)

    with open(os.path.join(output_dir, "id2label.json"), 'w') as f:
        json.dump(id2label, f, indent=2)

    print(f"Using {len(image_paths)} cards for train/val")

    processor = BeitImageProcessor.from_pretrained(
        "microsoft/beit-base-patch16-224",
        size=image_size,
        do_center_crop=False
    )

    train_dataset = YuGiOhCardDataset(
        image_paths=image_paths,
        label2id=label2id,
        processor=processor,
        transform=get_train_transforms(image_size),
    )

    val_dataset = YuGiOhCardDataset(
        image_paths=image_paths,
        label2id=label2id,
        processor=processor,
        transform=get_val_transforms(image_size),
    )

    return train_dataset, val_dataset, label2id, id2label


if __name__ == "__main__":
    IMAGE_DIR = "../card_images/reference_images_sorted"
    OUTPUT_DIR = "config"

    train_dataset, val_dataset, label2id, id2label = prepare_datasets(
        image_dir=IMAGE_DIR,
        output_dir=OUTPUT_DIR,
        image_size=224,
        seed=42
    )

    print(f"Total: {len(label2id)} cards")
