import cv2
import numpy as np
from ultralytics import YOLO
import os
from pathlib import Path

# Paths and params
model_path = 'runs/obb/train3/weights/best.pt'
input_dir = 'test_images'
output_dir = 'extracted_images'
annotated_output_dir = 'annotated_images'

target_class = 0
confidence_threshold = 0.8

# Load model
model = YOLO(model_path)

os.makedirs(output_dir, exist_ok=True)
os.makedirs(annotated_output_dir, exist_ok=True)

image_extensions = ['.jpg', '.jpeg', '.png']

print("Start processing...")

for filename in os.listdir(input_dir):
    if any(filename.lower().endswith(ext) for ext in image_extensions):
        image_path = os.path.join(input_dir, filename)
        print(f"Processing image: {filename}")

        image = cv2.imread(image_path)
        if image is None:
            continue
        annotated_image = image.copy()

        # Run inference
        results_list = model(image, verbose=False)
        results = results_list[0]
        file_base_name = Path(filename).stem

        # Extract detections
        if results.obb is not None:
            for i, det in enumerate(results.obb.xywhr):
                class_id = int(results.obb.cls[i])
                confidence = float(results.obb.conf[i])

                if class_id == target_class and confidence > confidence_threshold:
                    # Get OBB parameters
                    center_x, center_y, width, height, angle_rad = det.cpu().numpy()
                    angle_deg = np.rad2deg(angle_rad)

                    box_points = cv2.boxPoints(((center_x, center_y), (width, height), angle_deg))
                    box_points = box_points.astype(int)

                    print(f"  > Found class {class_id} with confidence {confidence:.2f}")

                    crop_width = int(round(width))
                    crop_height = int(round(height))

                    # Perspective transform to extract card
                    dst_pts = np.array([
                        [0, crop_height - 1],
                        [0, 0],
                        [crop_width - 1, 0],
                        [crop_width - 1, crop_height - 1]
                    ], dtype="float32")

                    M = cv2.getPerspectiveTransform(box_points.astype("float32"), dst_pts)
                    warped = cv2.warpPerspective(image, M, (crop_width, crop_height))

                    # Rotate if horizontal
                    if warped.shape[1] > warped.shape[0]:
                        print("    > Horizontal crop detected. Rotating 90 degrees.")
                        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

                    # Save extracted card
                    output_filename = f'{file_base_name}_obj_{i}_class_{class_id}.png'
                    output_path = os.path.join(output_dir, output_filename)
                    cv2.imwrite(output_path, warped)
                    print(f"    Saved UPRIGHT cropped object to: {output_path}")

                    # Draw on annotated image
                    cv2.polylines(annotated_image, [box_points], isClosed=True, color=(0, 255, 0), thickness=2)
                    for j, point in enumerate(box_points):
                        cv2.putText(annotated_image, str(j + 1), (point[0] + 5, point[1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        cv2.putText(annotated_image, f"({point[0]},{point[1]})", (point[0] + 25, point[1] + 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        annotated_filename = f'{file_base_name}_annotated.jpg'
        annotated_path = os.path.join(annotated_output_dir, annotated_filename)
        cv2.imwrite(annotated_path, annotated_image)
        print(f"  > Saved annotated image to: {annotated_path}")

print("\nProcessing complete.")