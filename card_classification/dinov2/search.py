import faiss
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import json
import argparse
import os

# Parse command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--query-folder", type=str, default="../extracted_cards_2_rotated/")
parser.add_argument("--k", type=int, default=3)
args = parser.parse_args()

print("Loading model...")

# Load the FAISS index and filename mappings
with open('FAISS/image_filenames-giant-enhanced-original.json', 'r') as f:
    image_filenames = json.load(f)

dino_model = "facebook/dinov2-giant"
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained(dino_model, use_fast=True)
model = AutoModel.from_pretrained(dino_model).to(device)
index = faiss.read_index("FAISS/vector-giant-enhanced-original.index")

query_folder = args.query_folder
k = args.k

if not os.path.isdir(query_folder):
    print(f"Error: '{query_folder}' is not a valid directory.")
    exit()

for filename in os.listdir(query_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(query_folder, filename)
        image = Image.open(image_path)

        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt").to(device)
            outputs = model(**inputs)

        embeddings = outputs.last_hidden_state.mean(dim=1)
        vector = embeddings.detach().cpu().numpy().astype(np.float32)
        faiss.normalize_L2(vector)

        d, i = index.search(vector, k)
        print(f"\n--- Top {k} matches for '{filename}' ---")
        for j in range(k):
            print(f"#{j+1}: {image_filenames[i[0][j]]}, Distance: {d[0][j]:.4f}")

print("\nDone.")

