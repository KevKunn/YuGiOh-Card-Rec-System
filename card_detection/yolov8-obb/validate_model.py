from ultralytics import YOLO

# Load trained model
model = YOLO("runs/obb/train/weights/best.pt")

# Validate on test set
metrics = model.val(
    data='../datasets/dataset_v3_augmented_v6/data.yaml',
    split='test'
)

# Print results
print(f"\nTest Set Results:")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")
