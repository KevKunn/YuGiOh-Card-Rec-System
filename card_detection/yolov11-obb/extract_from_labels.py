import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import random

# Parse a single OBB label line
def parse_obb_label(label_line):
    parts = label_line.strip().split()
    class_id = int(parts[0])
    coords = list(map(float, parts[1:]))
    box_points = np.array(coords).reshape(4, 2)
    return class_id, box_points

def denormalize_points(box_points, img_width, img_height):
    denorm_points = box_points.copy()
    denorm_points[:, 0] *= img_width
    denorm_points[:, 1] *= img_height
    return denorm_points.astype(np.int32)

# Order corner points consistently
def order_points(pts):
    pts_sorted = pts[np.argsort(pts[:, 1])]
    top_pts = pts_sorted[:2]
    bottom_pts = pts_sorted[2:]
    top_pts = top_pts[np.argsort(top_pts[:, 0])]
    bottom_pts = bottom_pts[np.argsort(bottom_pts[:, 0])]
    return np.array([top_pts[0], top_pts[1], bottom_pts[1], bottom_pts[0]], dtype="float32")

# Extract card image using perspective transform
def extract_card_from_obb(image, box_points):
    ordered_pts = order_points(box_points.astype("float32"))

    # Calculate dimensions
    width_top = np.linalg.norm(ordered_pts[0] - ordered_pts[1])
    width_bottom = np.linalg.norm(ordered_pts[3] - ordered_pts[2])
    height_left = np.linalg.norm(ordered_pts[0] - ordered_pts[3])
    height_right = np.linalg.norm(ordered_pts[1] - ordered_pts[2])

    crop_width = int(max(width_top, width_bottom))
    crop_height = int(max(height_left, height_right))

    # Apply perspective transform
    dst_pts = np.array([
        [0, 0],
        [crop_width - 1, 0],
        [crop_width - 1, crop_height - 1],
        [0, crop_height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(ordered_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (crop_width, crop_height))

    return warped

def process_dataset(images_dir, labels_dir, output_dir, target_classes=None,
                   min_card_size=50, visualize=False, sample_percentage=100, random_seed=42):
    os.makedirs(output_dir, exist_ok=True)

    if visualize:
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)

    # Get all label files
    all_label_files = sorted([f for f in os.listdir(labels_dir) if f.endswith('.txt')])

    # Sample if needed
    if sample_percentage < 100:
        random.seed(random_seed)
        sample_size = int(len(all_label_files) * sample_percentage / 100)
        label_files = random.sample(all_label_files, sample_size)
        label_files = sorted(label_files)
        print(f"Found {len(all_label_files)} label files")
        print(f"Randomly sampling {sample_percentage}% ({len(label_files)} files)")
        print(f"Random seed: {random_seed}")
    else:
        label_files = all_label_files
        print(f"Found {len(label_files)} label files")

    print(f"Target classes: {target_classes if target_classes else 'All'}")
    print(f"Output directory: {output_dir}")
    print("-" * 60)

    # Stats tracking
    total_extracted = 0
    skipped_files = 0
    stats = {'total_cards': 0, 'extracted': 0, 'too_small': 0}

    # Process each label file
    for label_file in label_files:
        label_path = os.path.join(labels_dir, label_file)

        base_name = Path(label_file).stem
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        image_path = None

        # Find matching image file
        for ext in image_extensions:
            potential_path = os.path.join(images_dir, base_name + ext)
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        if image_path is None:
            print(f"Warning: No image found for {label_file}")
            skipped_files += 1
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image {image_path}")
            skipped_files += 1
            continue

        img_height, img_width = image.shape[:2]

        if visualize:
            vis_image = image.copy()

        # Read all labels for this image
        with open(label_path, 'r') as f:
            lines = f.readlines()

        # Extract each card
        for i, line in enumerate(lines):
            if not line.strip():
                continue

            try:
                class_id, box_points_norm = parse_obb_label(line)
                stats['total_cards'] += 1

                # Filter by class if specified
                if target_classes is not None and class_id not in target_classes:
                    continue

                box_points = denormalize_points(box_points_norm, img_width, img_height)
                extracted_card = extract_card_from_obb(image, box_points)

                # Skip if too small
                if extracted_card.shape[0] < min_card_size or extracted_card.shape[1] < min_card_size:
                    stats['too_small'] += 1
                    continue

                output_filename = f"{base_name}_card{i}_class{class_id}.png"
                output_path = os.path.join(output_dir, output_filename)
                cv2.imwrite(output_path, extracted_card)

                total_extracted += 1
                stats['extracted'] += 1

                if visualize:
                    cv2.polylines(vis_image, [box_points], isClosed=True,
                                color=(0, 255, 0), thickness=2)
                    cv2.putText(vis_image, f"C{class_id}",
                              (box_points[0][0], box_points[0][1] - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            except Exception as e:
                print(f"Error processing card {i} in {label_file}: {str(e)}")
                continue

        if visualize:
            vis_filename = f"{base_name}_annotated.jpg"
            vis_path = os.path.join(vis_dir, vis_filename)
            cv2.imwrite(vis_path, vis_image)

        if (len(label_files)) and ((label_files.index(label_file) + 1) % 50 == 0):
            progress = (label_files.index(label_file) + 1) / len(label_files) * 100
            print(f"Progress: {progress:.1f}% - Extracted: {total_extracted} cards")

    print("-" * 60)
    print("Extraction Complete!")
    print(f"Total label files processed: {len(label_files)}")
    print(f"Skipped files: {skipped_files}")
    print(f"Total cards found: {stats['total_cards']}")
    print(f"Cards extracted: {stats['extracted']}")
    print(f"Cards too small: {stats['too_small']}")
    print(f"Output directory: {output_dir}")

def main():
    parser = argparse.ArgumentParser(
        description='Extract cards from detection dataset using ground truth labels'
    )
    parser.add_argument(
        '--images_dir',
        type=str,
        default='../datasets/dataset_v3/images/Train',
        help='Path to images directory'
    )
    parser.add_argument(
        '--labels_dir',
        type=str,
        default='../datasets/dataset_v3/labels/Train',
        help='Path to labels directory'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='extracted_cards_from_labels',
        help='Output directory for extracted cards'
    )
    parser.add_argument(
        '--classes',
        type=int,
        nargs='+',
        default=None,
        help='Target class IDs to extract (e.g., 0 1). If not specified, extracts all classes.'
    )
    parser.add_argument(
        '--min_size',
        type=int,
        default=50,
        help='Minimum card size (width or height) in pixels'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Save annotated images showing extraction boxes'
    )
    parser.add_argument(
        '--sample_percentage',
        type=float,
        default=100,
        help='Percentage of images to randomly sample (1-100). Default: 100 (all images)'
    )
    parser.add_argument(
        '--random_seed',
        type=int,
        default=42,
        help='Random seed for reproducibility. Default: 42'
    )

    args = parser.parse_args()

    if not 1 <= args.sample_percentage <= 100:
        print(f"Error: sample_percentage must be between 1 and 100, got {args.sample_percentage}")
        return

    if not os.path.exists(args.images_dir):
        print(f"Error: Images directory not found: {args.images_dir}")
        return

    if not os.path.exists(args.labels_dir):
        print(f"Error: Labels directory not found: {args.labels_dir}")
        return

    print("=" * 60)
    print("Card Extraction from Detection Dataset")
    print("=" * 60)

    process_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        target_classes=args.classes,
        min_card_size=args.min_size,
        visualize=args.visualize,
        sample_percentage=args.sample_percentage,
        random_seed=args.random_seed
    )

if __name__ == "__main__":
    main()
