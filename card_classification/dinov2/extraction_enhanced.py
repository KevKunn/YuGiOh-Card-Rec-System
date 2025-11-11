import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import faiss
import numpy as np
import os
import json
import cv2
import time

# Different DINOv2 model variants with their embedding dimensions
MODEL_CONFIGS = {
    "small": {"model": "facebook/dinov2-small", "vector_size": 384},
    "base": {"model": "facebook/dinov2-base", "vector_size": 768},
    "large": {"model": "facebook/dinov2-large", "vector_size": 1024},
    "giant": {"model": "facebook/dinov2-giant", "vector_size": 1536}
}

SELECTED_MODEL = "small"

# Model setup
config = MODEL_CONFIGS[SELECTED_MODEL]
dino_model = config["model"]
vector_size = config["vector_size"]

print(f"Starting extraction with {SELECTED_MODEL} model...")

# Load model and processor
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(dino_model, use_fast=True)
model = AutoModel.from_pretrained(dino_model).to(device)

# Collect all card images from the reference set
images = []
for root, dirs, files in os.walk('../card_images/reference_images_sorted'):
    for file in files:
        if file.endswith('jpg'):
            images.append(root + '/' + file)

print(f"Found {len(images)} images")

# Augmentation functions - simulate real-world capture conditions

def simulate_jpeg_compression(image, quality=20):
    # Heavy compression like you'd get from bad camera settings
    if isinstance(image, Image.Image):
        image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encimg = cv2.imencode('.jpg', image, encode_param)
    compressed = cv2.imdecode(encimg, 1)

    return Image.fromarray(cv2.cvtColor(compressed, cv2.COLOR_BGR2RGB))

def apply_multiple_degradations(image):
    # Combines several degradations for worst-case scenario
    if isinstance(image, Image.Image):
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    else:
        img_cv = image

    h, w = img_cv.shape[:2]
    low_res = cv2.resize(img_cv, (64, 90))
    upscaled = cv2.resize(low_res, (w, h))
    blurred = cv2.GaussianBlur(upscaled, (3, 3), 0.5)
    darkened = cv2.convertScaleAbs(blurred, alpha=0.4, beta=-30)
    noise = np.random.normal(0, 10, darkened.shape).astype(np.uint8)
    noisy = cv2.add(darkened, noise)

    return Image.fromarray(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))

def create_realistic_augmentations(clean_card_image):
    # Generate 8 different variations per card
    variations = []

    if isinstance(clean_card_image, Image.Image):
        img_cv = cv2.cvtColor(np.array(clean_card_image), cv2.COLOR_RGB2BGR)
        original_height, original_width = img_cv.shape[:2]
    else:
        img_cv = clean_card_image
        original_height, original_width = img_cv.shape[:2]
        clean_card_image = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    # Low resolution (small card in frame)
    low_res = cv2.resize(img_cv, (64, 90))
    upscaled = cv2.resize(low_res, (original_width, original_height))
    variations.append(Image.fromarray(cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)))

    # Dark lighting
    dark_version = cv2.convertScaleAbs(img_cv, alpha=0.3, beta=-50)
    variations.append(Image.fromarray(cv2.cvtColor(dark_version, cv2.COLOR_BGR2RGB)))

    # Bright/overexposed
    bright_version = cv2.convertScaleAbs(img_cv, alpha=1.5, beta=30)
    variations.append(Image.fromarray(cv2.cvtColor(bright_version, cv2.COLOR_BGR2RGB)))

    # heavy JPEG artifacts
    compressed = simulate_jpeg_compression(clean_card_image, quality=20)
    variations.append(compressed)

    # Motion blur
    blurred = cv2.GaussianBlur(img_cv, (5, 5), 1.5)
    variations.append(Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)))

    # Low contrast/washed out
    low_contrast = cv2.convertScaleAbs(img_cv, alpha=0.5, beta=50)
    variations.append(Image.fromarray(cv2.cvtColor(low_contrast, cv2.COLOR_BGR2RGB)))

    # Random noise
    noise = np.random.normal(0, 15, img_cv.shape).astype(np.uint8)
    noisy = cv2.add(img_cv, noise)
    variations.append(Image.fromarray(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB)))

    # Everything at once
    combined = apply_multiple_degradations(img_cv)
    variations.append(combined)

    return variations

def add_vector_to_index(embedding, index):
    # Convert to numpy and normalize for FAISS
    vector = embedding.detach().cpu().numpy()
    vector = np.float32(vector)
    faiss.normalize_L2(vector)
    index.add(vector)

# Create FAISS index for similarity search
index = faiss.IndexFlatL2(vector_size)
t0 = time.time()

enhanced_image_filenames = []
aug_types = ["low_res", "dark", "bright", "compressed", "blurred", "low_contrast", "noisy", "combined"]

print("Extracting features with augmentations...")

# Main extraction loop - process each card with augmentations
for idx, image_path in enumerate(images):
    img = Image.open(image_path).convert('RGB')

    # Extract features from original clean image
    with torch.no_grad():
        inputs = processor(images=img, return_tensors="pt").to(device)
        outputs = model(**inputs)
    features = outputs.last_hidden_state
    add_vector_to_index(features.mean(dim=1), index)
    enhanced_image_filenames.append(image_path + "_original")

    # Generate and process augmented versions
    augmented_images = create_realistic_augmentations(img)

    for i, aug_img in enumerate(augmented_images):
        with torch.no_grad():
            inputs = processor(images=aug_img, return_tensors="pt").to(device)
            outputs = model(**inputs)
        features = outputs.last_hidden_state
        add_vector_to_index(features.mean(dim=1), index)
        enhanced_image_filenames.append(f"{image_path}_{aug_types[i]}")

    if (idx + 1) % 100 == 0:
        print(f"Processed {idx+1}/{len(images)} cards")

elapsed = time.time() - t0
print(f"\nExtraction completed in {elapsed/60:.1f} minutes")
print(f"Total vectors: {len(enhanced_image_filenames)}")

# Save the index and filename mapping
index_filename = f"vector-dinov2-{SELECTED_MODEL}-enhanced.index"
json_filename = f"image_filenames-dinov2-{SELECTED_MODEL}-enhanced.json"

faiss.write_index(index, index_filename)
with open(json_filename, 'w') as f:
    json.dump(enhanced_image_filenames, f)

print(f"Saved {index_filename} and {json_filename}")