import numpy as np
import torch
import json
import os
from typing import List, Tuple
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from PIL import Image
import cv2
from rapidfuzz import fuzz, process as rapidfuzz_process

# Inference class for card classification
class CardClassifier:
    def __init__(self,
                 checkpoint_path: str = "checkpoints/qwen2.5-vl-7b-yugioh",
                 card_mapping_path: str = "../../yolo_video/card_id_name_mapping.json",
                 base_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 use_4bit: bool = True,
                 batch_size: int = None):

        self.checkpoint_path = checkpoint_path
        self.card_mapping_path = card_mapping_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        # Load card mappings
        self._load_card_mapping()
        self.all_card_names = list(set(self.card_mapping.values()))

        # Load model
        print(f"Loading model...")
        self.model, self.processor = self._load_model(base_model, checkpoint_path, use_4bit)

        # Auto-detect optimal batch size based on available VRAM
        if batch_size is None:
            if self.device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                available = vram_gb - 7
                self.batch_size = max(1, min(int(available / 1.5), 4))
            else:
                self.batch_size = 1
        else:
            self.batch_size = batch_size

        print(f"Batch size: {self.batch_size}")

    def _load_card_mapping(self):
        with open(self.card_mapping_path, 'r', encoding='utf-8') as f:
            self.card_mapping = json.load(f)

    def _load_model(self, base_model: str, checkpoint_path: str, use_4bit: bool):
        # Setup quantization
        bnb_config = None
        if use_4bit and self.device.type == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )

        processor = AutoProcessor.from_pretrained(base_model)

        model_kwargs = {
            "dtype": torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            "device_map": "auto" if self.device.type == "cuda" else None,
        }

        if bnb_config:
            model_kwargs["quantization_config"] = bnb_config

        # Try flash attention if available
        if self.device.type == "cuda":
            try:
                from transformers.utils import is_flash_attn_2_available
                if is_flash_attn_2_available():
                    model_kwargs["attn_implementation"] = "flash_attention_2"
            except:
                pass

        model = AutoModelForImageTextToText.from_pretrained(base_model, **model_kwargs)

        # Load fine-tuned LoRA weights
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model.eval()

        return model, processor

    def classify_cards(self, card_images: List[np.ndarray], k: int = 3) -> List[List[Tuple[str, float]]]:
        # Classify a list of card images
        if not card_images:
            return []

        # Process in batches
        results = []
        for i in range(0, len(card_images), self.batch_size):
            batch = card_images[i:i + self.batch_size]
            batch_results = self._classify_batch(batch, k)
            results.extend(batch_results)

        return results

    def _classify_batch(self, card_images: List[np.ndarray], k: int) -> List[List[Tuple[str, float]]]:
        # Process individual batch
        results = []
        for card_image in card_images:
            pil_image = self._preprocess_image(card_image)

            # Create prompt for the model
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": "What Yu-Gi-Oh card is this?"},
                    ],
                }
            ]

            # Prepare model inputs
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)

            # Generate prediction
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    temperature=0.1,
                    do_sample=False,
                )

            # Decode output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            card_name = output_text.strip()

            # Fuzzy matching to get top k matches
            if card_name:
                matches = rapidfuzz_process.extract(
                    card_name,
                    self.all_card_names,
                    scorer=fuzz.ratio,
                    limit=k
                )

                card_results = []
                for match_name, score, _ in matches:
                    if score >= 60:
                        confidence = score / 100.0
                        card_results.append((match_name, confidence))

                if card_results:
                    results.append(card_results)
                else:
                    results.append([("Unknown", 0.0)])
            else:
                results.append([("Unknown", 0.0)])

        return results

    def _preprocess_image(self, card_image: np.ndarray) -> Image.Image:
        # Convert numpy array to PIL image
        if card_image.dtype != np.uint8:
            card_image = (card_image * 255).astype(np.uint8)

        # BGR to RGB conversion
        if len(card_image.shape) == 3 and card_image.shape[2] == 3:
            card_image = cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB)

        return Image.fromarray(card_image)

    def get_best_match_names(self, classifications: List[List[Tuple[str, float]]]) -> List[str]:
        # Extract top prediction from each classification result
        names = []
        for classification in classifications:
            if classification and len(classification) > 0:
                names.append(classification[0][0])
            else:
                names.append("Unknown")
        return names


# Test the classifier
if __name__ == "__main__":
    classifier = CardClassifier(
        checkpoint_path="checkpoints/qwen2.5-vl-7b-yugioh",
        card_mapping_path="../../yolo_video/card_id_name_mapping.json"
    )

    # Try classifying a test image
    test_image = cv2.imread("path/to/image.jpg")
    if test_image is not None:
        results = classifier.classify_cards([test_image], k=3)
        print("Top 3 predictions:")
        for i, (card_name, confidence) in enumerate(results[0], 1):
            print(f"{i}. {card_name} ({confidence:.2%})")
