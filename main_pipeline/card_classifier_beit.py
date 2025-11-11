import numpy as np
import torch
from transformers import BeitForImageClassification, BeitImageProcessor
from PIL import Image
import json
import os
import cv2
from typing import List, Tuple, Optional
from torchvision import transforms
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", message=".*feature_extractor_type.*")


MODEL_CONFIGS = {
    'base': {
        'checkpoint_dir': 'beit_checkpoints/beit-base-ft22k-yugioh',
        'model_name': 'BEiT-base-ft22k'
    },
    'large': {
        'checkpoint_dir': 'beit_checkpoints/beit-large-ft22k-yugioh',
        'model_name': 'BEiT-large-ft22k'
    },
}


class CardClassifier:
    def __init__(self,
                 model_key: str = 'base',
                 card_mapping_path: str = "card_id_name_mapping.json",
                 display_names: bool = True):

        if model_key not in MODEL_CONFIGS:
            raise ValueError(f"Invalid model_key: {model_key}")

        self.model_config = MODEL_CONFIGS[model_key]
        self.checkpoint_dir = self.model_config['checkpoint_dir']
        self.model_name = self.model_config['model_name']

        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
        self.card_mapping_path = card_mapping_path
        self.display_names = display_names

        self._load_model()
        self._load_label_mappings()
        self._load_card_mapping()

    def _load_model(self):
        # Load fine-tuned BEiT model
        model_path = os.path.join(self.checkpoint_dir, "final_model")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        print(f"Loading BEiT model: {self.model_name}")

        self.model = BeitForImageClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        self.processor = BeitImageProcessor.from_pretrained("microsoft/beit-base-patch16-224")

        # Match training transforms
        image_size = self.processor.size.get("height", 224)
        self.transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
        ])

    def _load_label_mappings(self):
        # Load label mappings for the model
        config_dir = os.path.join(self.checkpoint_dir, "config")
        id2label_path = os.path.join(config_dir, "id2label.json")
        label2id_path = os.path.join(config_dir, "label2id.json")

        if not os.path.exists(id2label_path):
            raise FileNotFoundError(f"Label mapping not found: {id2label_path}")

        with open(id2label_path, 'r') as f:
            self.id2label = json.load(f)
            self.id2label = {int(k): v for k, v in self.id2label.items()}

        with open(label2id_path, 'r') as f:
            self.label2id = json.load(f)

    def _load_card_mapping(self):
        # Load card ID to name mapping
        if not os.path.exists(self.card_mapping_path):
            print("Warning: Card mapping not found")
            self.card_mapping = {}
            return

        with open(self.card_mapping_path, 'r', encoding='utf-8') as f:
            self.card_mapping = json.load(f)

    def classify_cards(self, card_images: List[np.ndarray], k: int = 3) -> List[List[Tuple[str, float]]]:
        # Classify multiple cards
        if not card_images:
            return []

        results = []
        for card_image in card_images:
            classification = self._classify_single_card(card_image, k)
            results.append(classification)

        return results

    def _classify_single_card(self, card_image: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        # Classify a single card using BEiT
        try:
            # Convert to PIL format
            if card_image.dtype != np.uint8:
                card_image = (card_image * 255).astype(np.uint8)

            if len(card_image.shape) == 3 and card_image.shape[2] == 3:
                card_image = cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB)

            pil_image = Image.fromarray(card_image)

            # Apply transforms
            pil_image = self.transform(pil_image)

            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Run inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # Get top k predictions
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_indices = torch.topk(probs, k=min(k, len(self.id2label)))

            # Format results with card names
            results = []
            for prob, idx in zip(top_probs[0], top_indices[0]):
                card_id = self.id2label[idx.item()]
                confidence = prob.item()

                if self.display_names and card_id in self.card_mapping:
                    card_display = self.card_mapping[card_id]
                elif self.display_names:
                    card_display = f"Unknown Card (ID: {card_id})"
                else:
                    card_display = card_id

                results.append((card_display, float(confidence)))

            return results

        except Exception as e:
            print(f"Error classifying card: {e}")
            return [("Unknown", 0.0)]

    def get_best_match_names(self, classifications: List[List[Tuple[str, float]]]) -> List[str]:
        # Extract best match names from classifications
        names = []
        for classification in classifications:
            if classification and len(classification) > 0:
                names.append(classification[0][0])
            else:
                names.append("Unknown")
        return names