#!/usr/bin/env python3
import os
import random
import numpy as np
from PIL import Image
import argparse
import glob
from pathlib import Path

# Read OBB labels
def read_obb_labels(label_path):
    labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 9:  # class + 8 coordinates
                        class_id = int(parts[0])
                        coords = [float(x) for x in parts[1:9]]
                        labels.append((class_id, coords))
    return labels

def write_obb_labels(label_path, labels):
    with open(label_path, 'w') as f:
        for class_id, coords in labels:
            coord_str = ' '.join(f'{coord:.6f}' for coord in coords)
            f.write(f'{class_id} {coord_str}\n')

def transform_coordinates(coords, x_offset, y_offset, orig_width, orig_height, new_width, new_height, flip_180=False):
    # Convert normalized coordinates to new stitched image
    transformed = []
    for i in range(0, 8, 2):
        abs_x = coords[i] * orig_width
        abs_y = coords[i + 1] * orig_height

        # Apply 180 flip if needed
        if flip_180:
            abs_x = orig_width - abs_x
            abs_y = orig_height - abs_y

        abs_x += x_offset
        abs_y += y_offset

        norm_x = abs_x / new_width
        norm_y = abs_y / new_height

        transformed.extend([norm_x, norm_y])

    return transformed

# Main stitching function
def stitch_two_images(img1_path, img2_path, labels1, labels2, output_image_path, output_label_path, mode='horizontal'):
    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    w1, h1 = img1.size
    w2, h2 = img2.size

    # Horizontal stitching
    if mode == 'horizontal':
        target_height = min(h1, h2)
        aspect1 = w1 / h1
        aspect2 = w2 / h2

        new_w1 = int(target_height * aspect1)
        new_w2 = int(target_height * aspect2)

        # Resize both images
        img1_resized = img1.resize((new_w1, target_height), Image.LANCZOS)
        img2_resized = img2.resize((new_w2, target_height), Image.LANCZOS)

        stitched_width = new_w1 + new_w2
        stitched_height = target_height
        stitched = Image.new('RGB', (stitched_width, stitched_height))

        # Paste images side by side
        stitched.paste(img1_resized, (0, 0))
        stitched.paste(img2_resized, (new_w1, 0))

        # Transform labels for both images
        stitched_labels = []

        for class_id, coords in labels1:
            transformed_coords = transform_coordinates(coords, 0, 0, w1, h1, stitched_width, stitched_height)
            stitched_labels.append((class_id, transformed_coords))

        for class_id, coords in labels2:
            transformed_coords = transform_coordinates(coords, new_w1, 0, w2, h2, stitched_width, stitched_height)
            stitched_labels.append((class_id, transformed_coords))

    # Vertical stitching
    else:
        target_width = min(w1, w2)
        aspect1 = w1 / h1
        aspect2 = w2 / h2

        new_h1 = int(target_width / aspect1)
        new_h2 = int(target_width / aspect2)

        img1_resized = img1.resize((target_width, new_h1), Image.LANCZOS)
        img2_resized = img2.resize((target_width, new_h2), Image.LANCZOS)

        # Flip first image for opponent view
        img1_flipped = img1_resized.rotate(180)

        stitched_width = target_width
        stitched_height = new_h1 + new_h2
        stitched = Image.new('RGB', (stitched_width, stitched_height))

        stitched.paste(img1_flipped, (0, 0))
        stitched.paste(img2_resized, (0, new_h1))

        stitched_labels = []

        for class_id, coords in labels1:
            transformed_coords = transform_coordinates(coords, 0, 0, target_width, new_h1, stitched_width, stitched_height, flip_180=True)
            stitched_labels.append((class_id, transformed_coords))

        for class_id, coords in labels2:
            transformed_coords = transform_coordinates(coords, 0, new_h1, target_width, new_h2, stitched_width, stitched_height, flip_180=False)
            stitched_labels.append((class_id, transformed_coords))

    # Save output
    stitched.save(output_image_path, quality=95)
    write_obb_labels(output_label_path, stitched_labels)

    return stitched_width, stitched_height, len(stitched_labels)

def main():
    parser = argparse.ArgumentParser(description='Stitch two labeled images together')
    parser.add_argument('--input-dir', default='/home/kev/Documents/cardbase/card_detection/augmentation/dataset_v3',
                        help='Path to dataset directory')
    parser.add_argument('--output-dir', default='/home/kev/Documents/cardbase/card_detection/augmentation/dataset_v3_stitched',
                        help='Path to output directory')
    parser.add_argument('--num-samples', type=int, default=200,
                        help='Number of stitched samples to generate')
    parser.add_argument('--mode', choices=['horizontal', 'vertical', 'random'], default='vertical',
                        help='Stitching mode: horizontal, vertical, or random')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Setup paths
    input_images_dir = os.path.join(args.input_dir, 'images', 'Train')
    input_labels_dir = os.path.join(args.input_dir, 'labels', 'Train')

    output_images_dir = os.path.join(args.output_dir, 'images', 'Train')
    output_labels_dir = os.path.join(args.output_dir, 'labels', 'Train')

    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)

    # Find all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    all_image_files = []
    for ext in image_extensions:
        all_image_files.extend(glob.glob(os.path.join(input_images_dir, ext)))

    # Filter to images with valid labels
    image_files = []
    for img_path in all_image_files:
        img_name = Path(img_path).stem
        label_path = os.path.join(input_labels_dir, f"{img_name}.txt")
        if os.path.exists(label_path):
            labels = read_obb_labels(label_path)
            if labels:
                image_files.append(img_path)

    print(f"Found {len(all_image_files)} total images, {len(image_files)} with labels")

    if len(image_files) < 2:
        print("Error: Need at least 2 images to create stitched samples")
        return

    # Generate stitched samples
    successful_stitches = 0
    for i in range(args.num_samples):
        try:
            # Pick two random images
            img1_path, img2_path = random.sample(image_files, 2)

            img1_name = Path(img1_path).stem
            img2_name = Path(img2_path).stem

            label1_path = os.path.join(input_labels_dir, f"{img1_name}.txt")
            label2_path = os.path.join(input_labels_dir, f"{img2_name}.txt")

            labels1 = read_obb_labels(label1_path)
            labels2 = read_obb_labels(label2_path)

            if not labels1 and not labels2:
                continue

            # Using vertical mode for two-player game layout
            current_mode = 'vertical'

            output_name = f"stitched_{img1_name}_{img2_name}_{current_mode}_{i:04d}"
            output_image_path = os.path.join(output_images_dir, f"{output_name}.jpg")
            output_label_path = os.path.join(output_labels_dir, f"{output_name}.txt")

            width, height, num_labels = stitch_two_images(
                img1_path, img2_path, labels1, labels2,
                output_image_path, output_label_path, current_mode
            )

            successful_stitches += 1

            if (successful_stitches) % 10 == 0:
                print(f"Generated {successful_stitches} stitched images...")

        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            print(f"Image 1: {img1_path}")
            print(f"Image 2: {img2_path}")
            print(f"Label 1: {label1_path} (exists: {os.path.exists(label1_path)})")
            print(f"Label 2: {label2_path} (exists: {os.path.exists(label2_path)})")
            continue
    print(f"\nSuccessfully generated {successful_stitches} stitched images")
    print(f"Output saved to: {args.output_dir}")

    # Copy yaml config if it exists
    input_yaml = os.path.join(args.input_dir, 'data.yaml')
    output_yaml = os.path.join(args.output_dir, 'data.yaml')
    if os.path.exists(input_yaml):
        import shutil
        shutil.copy2(input_yaml, output_yaml)
        print(f"Copied data.yaml to output directory")

if __name__ == "__main__":
    main()