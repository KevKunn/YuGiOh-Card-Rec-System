from ultralytics import YOLO

model = YOLO('train_scripts/runs/obb/train_yolov11l/weights/best.pt')

results = model.predict('/home/kev/Documents/cardbase/card_detection/benchmark_suite/test_frames/images/', save=True, conf=0.01)
