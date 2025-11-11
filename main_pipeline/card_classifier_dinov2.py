import faiss
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import json
import os
import cv2
from typing import List, Tuple, Optional

MODEL_CONFIGS = {
    'small': {'name': 'facebook/dinov2-small', 'dim': 384},
    'base': {'name': 'facebook/dinov2-base', 'dim': 768},
    'large': {'name': 'facebook/dinov2-large', 'dim': 1024},
    'giant': {'name': 'facebook/dinov2-giant', 'dim': 1536},
}


class CardClassifier:
    def __init__(self,
                 model_key: str = 'giant',
                 faiss_index_path: Optional[str] = None,
                 filenames_path: Optional[str] = None,
                 card_mapping_path: str = "card_id_name_mapping.json",
                 display_names: bool = True):

        if model_key not in MODEL_CONFIGS:
            raise ValueError(f"Invalid model_key: {model_key}")

        self.model_config = MODEL_CONFIGS[model_key]
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        # Auto-generate paths if not provided
        if faiss_index_path is None:
            self.faiss_index_path = f"FAISS_index/vector-{model_key}-enhanced-original.index"
        else:
            self.faiss_index_path = faiss_index_path

        if filenames_path is None:
            self.filenames_path = f"FAISS_index/image_filenames-{model_key}-enhanced-original.json"
        else:
            self.filenames_path = filenames_path

        self.card_mapping_path = card_mapping_path
        self.display_names = display_names

        self._load_model()
        self._load_faiss_index()
        self._load_card_mapping()

    def _load_model(self):
        # Load DINOv2 model and image processor
        print(f"Loading DINOv2 model: {self.model_config['name']}")
        self.processor = AutoImageProcessor.from_pretrained(self.model_config['name'], use_fast=True)
        self.model = AutoModel.from_pretrained(self.model_config['name']).to(self.device)
        self.model.eval()

    def _load_faiss_index(self):
        # Load FAISS index for nearest neighbor search
        print(f"Loading FAISS index...")
        self.index = faiss.read_index(self.faiss_index_path)

        with open(self.filenames_path, 'r') as f:
            self.image_filenames = json.load(f)

    def _load_card_mapping(self):
        # Load card ID to name mapping
        if not os.path.exists(self.card_mapping_path):
            print(f"Warning: Card mapping not found")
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
        # Classify a single card using DINOv2 + FAISS
        try:
            # Convert to PIL format
            if card_image.dtype != np.uint8:
                card_image = (card_image * 255).astype(np.uint8)

            if len(card_image.shape) == 3 and card_image.shape[2] == 3:
                card_image = cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB)

            pil_image = Image.fromarray(card_image)

            # Extract features using DINOv2
            with torch.no_grad():
                inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)

            # Get embeddings and normalize
            embeddings = outputs.last_hidden_state.mean(dim=1)
            vector = embeddings.detach().cpu().numpy().astype(np.float32)
            faiss.normalize_L2(vector)

            # Search FAISS index for nearest neighbors
            distances, indices = self.index.search(vector, k)

            # Format results with card names
            results = []
            for j in range(k):
                idx = indices[0][j]
                distance = distances[0][j]
                if idx < len(self.image_filenames):
                    card_filename = self.image_filenames[idx]
                    card_id = os.path.basename(card_filename).split('.')[0]

                    if self.display_names and card_id in self.card_mapping:
                        card_display = self.card_mapping[card_id]
                    elif self.display_names:
                        card_display = f"Unknown Card (ID: {card_id})"
                    else:
                        card_display = card_id

                    results.append((card_display, float(distance)))

            return results

        except Exception as e:
            print(f"Error classifying card: {e}")
            return [("Unknown", 1.0)]

    def get_best_match_names(self, classifications: List[List[Tuple[str, float]]]) -> List[str]:
        # Extract best match names from classifications
        names = []
        for classification in classifications:
            if classification and len(classification) > 0:
                names.append(classification[0][0])
            else:
                names.append("Unknown")
        return names