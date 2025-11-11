from ultralytics import YOLO

model = YOLO("pretrained/yolo11s-obb.pt")

results = model.train(
  data='/home/kev/Documents/cardbase/card_detection/datasets/dataset_v3_augmented_v6/data.yaml',
  epochs=150,
  batch=40,
  imgsz=640,
  scale=0.3,
  mosaic=1.0,
  mixup=0.05,
  copy_paste=0.2,
  device="0",
  cos_lr=True,
  patience=50,
)

metrics = model.val()
print(f"\nValidation Results:")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
