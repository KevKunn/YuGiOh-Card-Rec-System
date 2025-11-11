import numpy as np
import torch
import json
import os
import cv2
import re
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from rapidfuzz import fuzz, process


def load_qwen_model(model_name="Qwen/Qwen2.5-VL-7B-Instruct", use_4bit=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 4-bit quantization for memory efficiency
    quantization_config = None
    if use_4bit and device == "cuda":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

    # Load processor with custom pixel limits
    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    model_kwargs = {
        "dtype": torch.bfloat16 if device == "cuda" else torch.float32,
        "device_map": device if device != "cpu" else None,
    }

    if quantization_config:
        model_kwargs["quantization_config"] = quantization_config

    # Try to use Flash Attention 2 if available
    if device == "cuda":
        try:
            from transformers.utils import is_flash_attn_2_available
            if is_flash_attn_2_available():
                model_kwargs["attn_implementation"] = "flash_attention_2"
        except:
            pass

    model = AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)
    model.eval()

    return model, processor


def estimate_batch_size(vram_gb, use_4bit=True):
    # Rough estimation based on available VRAM
    model_memory = 6 if use_4bit else 14
    available = vram_gb - model_memory - 1
    batch_size = max(1, int(available / 1.2))
    return min(batch_size, 4)


# Prompt Templates
# Different prompts tested during experiments
PROMPT_TEMPLATES = {
    "simple": "What Yu-Gi-Oh card is this?",
    "detailed": (
        "This is a Yu-Gi-Oh trading card. "
        "Identify the exact card name based on the artwork and card design. "
        "Only output the card name, nothing else."
    ),
    "structured": (
        "Analyze this Yu-Gi-Oh trading card image. "
        "Identify the exact card name. "
        "Output only the card name."
    ),
    "with_fallback": (
        "What Yu-Gi-Oh card is shown in this image? "
        "If you are uncertain, output 'Unknown' followed by the card type (Monster/Spell/Trap)."
    ),
    "json_format": (
        "Identify this Yu-Gi-Oh card. "
        'Output in JSON format: {"card_name": "...", "confidence": 0.0-1.0}'
    ),
    "artwork_focused": (
        "Look at the artwork and visual design of this Yu-Gi-Oh card. "
        "What is the name of this card? "
        "Provide only the card name."
    ),
}


def get_prompt_template(template_name="detailed"):
    return PROMPT_TEMPLATES.get(template_name.lower(), PROMPT_TEMPLATES["detailed"])


def preprocess_card_image(card_image):
    # Normalize to uint8 if needed
    if card_image.dtype != np.uint8:
        card_image = (card_image * 255).astype(np.uint8)

    # Convert BGR to RGB
    if len(card_image.shape) == 3 and card_image.shape[2] == 3:
        card_image = cv2.cvtColor(card_image, cv2.COLOR_BGR2RGB)

    return Image.fromarray(card_image)


def parse_model_outputs_batch(output_texts, card_database, k=3, similarity_threshold=80.0):
    results = []

    for output_text in output_texts:
        output_text = output_text.strip()

        # Handle empty or unknown outputs
        if not output_text or output_text.lower() in ["unknown", "none"]:
            results.append([("Unknown", 0.0)])
            continue

        # Extract JSON if present
        try:
            json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
            if json_match:
                json_data = json.loads(json_match.group())
                if "card_name" in json_data:
                    output_text = json_data["card_name"]
        except:
            pass

        # Clean up the output
        output_text = re.sub(r'^(the card is |this is |card name: )', '', output_text, flags=re.IGNORECASE)
        output_text = re.sub(r'(\.|\!|\?)$', '', output_text).strip()

        # Fuzzy match to find closest card name
        card_names = list(card_database.values())
        matches = process.extract(output_text, card_names, scorer=fuzz.ratio, limit=k)

        # Filter by similarity threshold
        card_matches = []
        for match_name, score, _ in matches:
            if score >= similarity_threshold:
                card_matches.append((match_name, score / 100.0))

        if not card_matches:
            card_matches = [("Unknown", 0.0)]

        results.append(card_matches)

    return results


# Main Classifier
class CardClassifier:
    def __init__(self,
                 card_mapping_path="card_id_name_mapping.json",
                 display_names=True,
                 model_name="Qwen/Qwen2.5-VL-7B-Instruct",
                 use_4bit=True,
                 prompt_template="detailed",
                 batch_size=None):

        self.card_mapping_path = card_mapping_path
        self.display_names = display_names
        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        # Load card mappings
        if not os.path.exists(card_mapping_path):
            raise FileNotFoundError(f"Card mapping not found: {card_mapping_path}")

        with open(card_mapping_path, 'r', encoding='utf-8') as f:
            self.card_mapping = json.load(f)
        print(f"Loaded {len(self.card_mapping)} cards")

        # Load model
        print("Loading model...")
        self.model, self.processor = load_qwen_model(model_name, use_4bit)

        # Set batch size based on VRAM or user input
        if batch_size is None:
            if self.device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                self.batch_size = estimate_batch_size(vram_gb, use_4bit)
            else:
                self.batch_size = 1
        else:
            self.batch_size = batch_size

        self.prompt_template = get_prompt_template(prompt_template)
        print(f"Batch size: {self.batch_size}")

    def classify_cards(self, card_images, k=3):
        if not card_images:
            return []

        # Process in batches
        results = []
        for i in range(0, len(card_images), self.batch_size):
            batch = card_images[i:i + self.batch_size]
            batch_results = self._classify_batch(batch, k)
            results.extend(batch_results)

        return results

    def _classify_batch(self, card_images, k=3):
        try:
            # Preprocess images
            pil_images = [preprocess_card_image(img) for img in card_images]

            # Build messages for inference
            messages_batch = []
            for pil_image in pil_images:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_image},
                            {"type": "text", "text": self.prompt_template},
                        ],
                    }
                ]
                messages_batch.append(messages)

            # Run model inference
            outputs = []
            for messages in messages_batch:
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

                outputs.append(output_text)

            # Match outputs to known cards
            results = parse_model_outputs_batch(outputs, self.card_mapping, k=k)
            return results

        except Exception as e:
            print(f"Error: {e}")
            return [[("Unknown", 0.0)] for _ in card_images]

    def get_best_match_names(self, classifications):
        # Extract top-1 predictions
        names = []
        for classification in classifications:
            if classification:
                names.append(classification[0][0])
            else:
                names.append("Unknown")
        return names

    def set_display_mode(self, display_names):
        self.display_names = display_names

    def set_prompt_template(self, template_name):
        self.prompt_template = get_prompt_template(template_name)
