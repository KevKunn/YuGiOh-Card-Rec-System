import os
import json
import cv2
import numpy as np
from PIL import Image
import random

# Data preparation class for fine-tuning dataset
class DataPreparation:
    def __init__(self,
                 reference_images_dir: str = "../card_images/reference_images_sorted",
                 card_mapping_path: str = "../../yolo_video/card_id_name_mapping.json",
                 output_dir: str = "dataset",
                 augmented_train_dir: str = "dataset/augmented/train",
                 augmented_val_dir: str = "dataset/augmented/val"):

        self.reference_images_dir = reference_images_dir
        self.card_mapping_path = card_mapping_path
        self.output_dir = output_dir
        self.augmented_train_dir = augmented_train_dir
        self.augmented_val_dir = augmented_val_dir

        # Create output directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.augmented_train_dir, exist_ok=True)
        os.makedirs(self.augmented_val_dir, exist_ok=True)

        # Load card data
        self._load_card_mapping()
        self._load_reference_images()

    def _load_card_mapping(self):
        print(f"Loading card mappings...")
        with open(self.card_mapping_path, 'r', encoding='utf-8') as f:
            self.card_mapping = json.load(f)

    def _load_reference_images(self):
        print(f"Scanning reference images...")
        self.reference_images = []

        # Scan through all reference card images
        for filename in os.listdir(self.reference_images_dir):
            if filename.endswith('.jpg') or filename.endswith('.png'):
                card_id = os.path.splitext(filename)[0]

                # Only include cards we have mappings for
                if card_id in self.card_mapping:
                    image_path = os.path.join(self.reference_images_dir, filename)
                    card_name = self.card_mapping[card_id]
                    self.reference_images.append({
                        'card_id': card_id,
                        'card_name': card_name,
                        'image_path': image_path
                    })

        print(f"Found {len(self.reference_images)} cards")

    def augment_image(self, image: np.ndarray, seed: int = None) -> np.ndarray:
        # Augmentation pipeline - simulates real-world video conditions
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        img = image.copy()

        # JPEG compression artifacts
        quality = random.randint(20, 80)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encoded = cv2.imencode('.jpg', img, encode_param)
        img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        # Gaussian blur (motion blur simulation)
        if random.random() > 0.3:
            kernel_size = random.choice([3, 5])
            sigma = random.uniform(0.5, 2.0)
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

        # Adjust brightness and contrast
        alpha = random.uniform(0.6, 1.4)
        beta = random.randint(-30, 30)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # Add noise
        if random.random() > 0.5:
            noise_sigma = random.randint(5, 15)
            noise = np.random.normal(0, noise_sigma, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Small rotation to simulate camera angle
        if random.random() > 0.5:
            angle = random.uniform(-5, 5)
            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        return img

    def create_augmented_dataset(self,
                                  num_train_augmentations: int = 2,
                                  num_val_augmentations: int = 1,
                                  val_subset_ratio: float = 0.15):

        print("Creating dataset...")

        train_data = []
        val_data = []

        # Split cards into train/val
        random.shuffle(self.reference_images)
        num_val_cards = int(len(self.reference_images) * val_subset_ratio)
        val_card_indices = set(random.sample(range(len(self.reference_images)), num_val_cards))

        # Loop through all cards
        for idx, card_info in enumerate(self.reference_images):
            card_id = card_info['card_id']
            card_name = card_info['card_name']
            image_path = card_info['image_path']

            image = cv2.imread(image_path)
            if image is None:
                continue

            # Add clean version to training
            train_data.append(self._create_conversation_entry(
                card_id=card_id,
                card_name=card_name,
                image_path=image_path,
                entry_id=f"{card_id}_clean"
            ))

            # Generate augmented training examples
            for aug_idx in range(num_train_augmentations):
                augmented_img = self.augment_image(image, seed=idx * 100 + aug_idx)
                aug_filename = f"{card_id}_aug{aug_idx}.jpg"
                aug_path = os.path.join(self.augmented_train_dir, aug_filename)

                cv2.imwrite(aug_path, augmented_img)

                train_data.append(self._create_conversation_entry(
                    card_id=card_id,
                    card_name=card_name,
                    image_path=aug_path,
                    entry_id=f"{card_id}_aug{aug_idx}"
                ))

            # Generate validation examples for selected cards
            if idx in val_card_indices:
                for val_aug_idx in range(num_val_augmentations):
                    augmented_img = self.augment_image(image, seed=idx * 1000 + val_aug_idx + 500)
                    val_aug_filename = f"{card_id}_val_aug{val_aug_idx}.jpg"
                    val_aug_path = os.path.join(self.augmented_val_dir, val_aug_filename)

                    cv2.imwrite(val_aug_path, augmented_img)

                    val_data.append(self._create_conversation_entry(
                        card_id=card_id,
                        card_name=card_name,
                        image_path=val_aug_path,
                        entry_id=f"{card_id}_val_aug{val_aug_idx}"
                    ))

            if (idx + 1) % 1000 == 0:
                print(f"Processed {idx + 1}/{len(self.reference_images)} cards")

        # Write JSON files
        train_json_path = os.path.join(self.output_dir, "train.json")
        val_json_path = os.path.join(self.output_dir, "val.json")

        with open(train_json_path, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)

        with open(val_json_path, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, indent=2, ensure_ascii=False)

        print(f"\nTraining examples: {len(train_data)}")
        print(f"Validation examples: {len(val_data)}")
        print("Dataset saved.")

    def _create_conversation_entry(self, card_id: str, card_name: str,
                                    image_path: str, entry_id: str):
        # Creates a single training example in the Qwen format
        return {
            "id": entry_id,
            "image": image_path,
            "conversations": [
                {
                    "from": "user",
                    "value": "<image>\nWhat Yu-Gi-Oh card is this?"
                },
                {
                    "from": "assistant",
                    "value": card_name
                }
            ]
        }


def main():
    data_prep = DataPreparation(
        reference_images_dir="../card_images/reference_images_sorted",
        card_mapping_path="../../yolo_video/card_id_name_mapping.json",
        output_dir="dataset"
    )

    data_prep.create_augmented_dataset(
        num_train_augmentations=2,
        num_val_augmentations=1,
        val_subset_ratio=0.15
    )


if __name__ == "__main__":
    main()
