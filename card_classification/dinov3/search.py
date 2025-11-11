import faiss
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import json
import argparse
import os

# Model configurations
MODEL_CONFIGS = {
    'vits16': {'name': 'facebook/dinov3-vits16-pretrain-lvd1689m', 'dim': 384},
    'vitb16': {'name': 'facebook/dinov3-vitb16-pretrain-lvd1689m', 'dim': 768},
    'vitl16': {'name': 'facebook/dinov3-vitl16-pretrain-lvd1689m', 'dim': 1024},
    'vith16plus': {'name': 'facebook/dinov3-vith16plus-pretrain-lvd1689m', 'dim': 1280}
}
ACTIVE_MODEL = 'vith16plus'

# Parse command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--query-folder", type=str, default="../extracted_cards_2_rotated/")
parser.add_argument("--k", type=int, default=3)
args = parser.parse_args()

index_filename = f"FAISS/vector-dinov3-{ACTIVE_MODEL}-enhanced.index"
json_filename = f"FAISS/image_filenames-dinov3-{ACTIVE_MODEL}-enhanced.json"

print(f"Loading {ACTIVE_MODEL} model...")

# Load the FAISS index and filename mappings
with open(json_filename, 'r') as f:
    image_filenames = json.load(f)

dino_model = MODEL_CONFIGS[ACTIVE_MODEL]['name']
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(dino_model, use_fast=True)
model = AutoModel.from_pretrained(dino_model).to(device)
index = faiss.read_index(index_filename)

query_folder = args.query_folder
k = args.k

# Check if query folder exists
if not os.path.isdir(query_folder):
    print(f"Error: '{query_folder}' is not a valid directory.")
    exit()

# Search for each image in the query folder
for filename in os.listdir(query_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(query_folder, filename)
        image = Image.open(image_path)

        # Extract features
        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt").to(device)
            outputs = model(**inputs)

        # Prepare vector for search
        embeddings = outputs.last_hidden_state.mean(dim=1)
        vector = embeddings.detach().cpu().numpy().astype(np.float32)
        faiss.normalize_L2(vector)

        # Find top-k nearest neighbors
        d, i = index.search(vector, k)
        print(f"\n--- Top {k} matches for '{filename}' ---")
        for j in range(k):
            print(f"#{j+1}: {image_filenames[i[0][j]]}, Distance: {d[0][j]:.4f}")

print("\nDone.")

