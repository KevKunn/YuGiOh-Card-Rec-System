import os
import cv2
import numpy as np
import albumentations as A
from sklearn.model_selection import train_test_split
import shutil

# Load OBB labels from text file
def get_4_point_obb_labels(label_path):
    labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 9:  # class + 8 coords (4 points x,y)
                    class_id = int(parts[0])
                    corners = np.array([float(p) for p in parts[1:9]]).reshape(4, 2).tolist()
                    labels.append({'class_id': class_id, 'corners': corners})
    return labels


# Save labels back to file
def save_4_point_obb_labels(label_path, labels):
    with open(label_path, 'w') as f:
        for label in labels:
            class_id = label['class_id']
            coords_flat = [coord for corner in label['corners'] for coord in corner]
            coords_str = ' '.join([f'{c:.6f}' for c in coords_flat])
            f.write(f'{class_id} {coords_str}\n')


def augment_and_save(image, labels, output_image_path, output_label_path, transform):
    img_h, img_w, _ = image.shape

    # Convert normalized corners to absolute keypoints
    keypoints = []
    class_labels = []
    for label in labels:
        class_id = label['class_id']
        for corner in label['corners']:
            x = corner[0] * img_w
            y = corner[1] * img_h
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            keypoints.append([x, y])
            class_labels.append(class_id)

    try:
        # Apply augmentation
        augmented = transform(image=image, keypoints=keypoints, class_labels=class_labels)

        aug_image = augmented['image']
        aug_keypoints = augmented['keypoints']
        aug_class_labels = augmented['class_labels']

        new_h, new_w, _ = aug_image.shape

        # Rebuild labels from transformed keypoints
        new_labels = []
        for i in range(0, len(aug_keypoints), 4):
            if i + 3 < len(aug_keypoints):
                if len(set(aug_class_labels[i:i + 4])) == 1:
                    box_corners_pixels = aug_keypoints[i:i + 4]
                    normalized_corners = [[pt[0] / new_w, pt[1] / new_h] for pt in box_corners_pixels]
                    new_labels.append({
                        'class_id': aug_class_labels[i],
                        'corners': normalized_corners
                    })

        # Only save if we got valid labels after augmentation
        if new_labels:
            cv2.imwrite(output_image_path, aug_image)
            save_4_point_obb_labels(output_label_path, new_labels)

    except Exception as e:
        print(f"Could not apply transform to {os.path.basename(output_image_path)}: {e}")


# Main processing function
def process_dataset(original_dataset_dir, new_dataset_dir, img_size=640, test_size=0.1, val_size=0.2):
    original_images_dir = os.path.join(original_dataset_dir, 'images', 'Train')
    original_labels_dir = os.path.join(original_dataset_dir, 'labels', 'Train')

    train_dir = os.path.join(new_dataset_dir, 'train')
    val_dir = os.path.join(new_dataset_dir, 'val')
    test_dir = os.path.join(new_dataset_dir, 'test')

    # Create output directories
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(os.path.join(d, 'images'), exist_ok=True)
        os.makedirs(os.path.join(d, 'labels'), exist_ok=True)

    # Collect all valid images
    all_images = []
    for img_name in os.listdir(original_images_dir):
        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            label_name = os.path.splitext(img_name)[0] + '.txt'
            label_path = os.path.join(original_labels_dir, label_name)
            if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
                all_images.append(img_name)

    # Split into train/val/test
    train_val_images, test_images = train_test_split(all_images, test_size=test_size, random_state=42)
    train_images, val_images = train_test_split(train_val_images, test_size=val_size / (1 - test_size), random_state=42)

    # Augmentations
    augmentation_pipeline = A.Compose([
        A.Rotate(limit=(180, 180), p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.ColorJitter(p=0.3),
        A.MotionBlur(p=0.2),
        A.GaussNoise(p=0.2),
        A.Resize(height=img_size, width=img_size)
    ], keypoint_params=A.KeypointParams(format='xy', label_fields=['class_labels']))

    # Just resize for validation/test sets
    resize_pipeline = A.Compose([
        A.Resize(height=img_size, width=img_size)
    ], keypoint_params=A.KeypointParams(format='xy', label_fields=['class_labels']))

    # Process training set with augmentation
    print(f"Processing and augmenting {len(train_images)} training images...")
    for img_name in train_images:
        img_path = os.path.join(original_images_dir, img_name)
        label_path = os.path.join(original_labels_dir, os.path.splitext(img_name)[0] + '.txt')
        image = cv2.imread(img_path)
        if image is None: continue
        labels = get_4_point_obb_labels(label_path)
        if labels:
            # Create 4 augmented versions per image
            for i in range(4):
                augmented_name = f"aug_{i}_{os.path.splitext(img_name)[0]}.jpg"
                output_image_path = os.path.join(train_dir, 'images', augmented_name)
                output_label_path = os.path.join(train_dir, 'labels', os.path.splitext(augmented_name)[0] + '.txt')
                augment_and_save(image, labels, output_image_path, output_label_path, augmentation_pipeline)

    # Process validation set
    print(f"Processing {len(val_images)} validation images (resizing only)...")
    for img_name in val_images:
        img_path = os.path.join(original_images_dir, img_name)
        label_path = os.path.join(original_labels_dir, os.path.splitext(img_name)[0] + '.txt')
        image = cv2.imread(img_path)
        if image is None: continue
        labels = get_4_point_obb_labels(label_path)
        if labels:
            output_image_path = os.path.join(val_dir, 'images', os.path.splitext(img_name)[0] + '.jpg')
            output_label_path = os.path.join(val_dir, 'labels', os.path.splitext(img_name)[0] + '.txt')
            augment_and_save(image, labels, output_image_path, output_label_path, resize_pipeline)

    # Process test set
    print(f"Processing {len(test_images)} test images (resizing only)...")
    for img_name in test_images:
        img_path = os.path.join(original_images_dir, img_name)
        label_path = os.path.join(original_labels_dir, os.path.splitext(img_name)[0] + '.txt')
        image = cv2.imread(img_path)
        if image is None: continue
        labels = get_4_point_obb_labels(label_path)
        if labels:
            output_image_path = os.path.join(test_dir, 'images', os.path.splitext(img_name)[0] + '.jpg')
            output_label_path = os.path.join(test_dir, 'labels', os.path.splitext(img_name)[0] + '.txt')
            augment_and_save(image, labels, output_image_path, output_label_path, resize_pipeline)

    # Create YOLO data.yaml config
    dataset_yaml_content = f"""
train: {os.path.abspath(os.path.join(train_dir, 'images'))}
val: {os.path.abspath(os.path.join(val_dir, 'images'))}
test: {os.path.abspath(os.path.join(test_dir, 'images'))}

nc: 2
names: ['class_0', 'class_1']
"""
    with open(os.path.join(new_dataset_dir, 'data.yaml'), 'w') as f:
        f.write(dataset_yaml_content)

    print("\nDataset processing complete.")
    print(f"New dataset created at: {os.path.abspath(new_dataset_dir)}")


# Paths for my dataset
original_dataset_directory = '/home/kev/Documents/cardbase/card_detection/augmentation/dataset_v3_combined'
new_dataset_directory = '/home/kev/Documents/cardbase/card_detection/augmentation/dataset_v3_augmented'

if "path/to/your" in original_dataset_directory or "path/to/your" in new_dataset_directory:
    print("Please update the 'original_dataset_directory' and 'new_dataset_directory' variables in the script before running.")
else:
    process_dataset(original_dataset_directory, new_dataset_directory)