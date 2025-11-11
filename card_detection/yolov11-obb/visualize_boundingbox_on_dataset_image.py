import cv2
import numpy as np
import os

# Paths to image and annotation
image_path = "/home/kev/Downloads/images/annotated_image/Dataset02 - 95 of 666.jpeg"
annotation_path = "/home/kev/Downloads/images/annotated_image/Dataset02 - 95 of 666.txt"
output_path = "output_with_boxes.jpg"

colors = {
    0: (0,0,255),
    1: (225,0,0),
}
default_color = (86, 87, 240)
box_thickness = 14

def draw_bounding_boxes():
    if not os.path.exists(annotation_path):
        print(f"Error: Annotation file not found at '{annotation_path}'")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read the image file at '{image_path}'")
        print("Please make sure you have set the correct 'image_path' in the script.")
        return

    img_height, img_width, _ = image.shape

    with open(annotation_path, 'r') as f:
        lines = f.readlines()

    print(f"Found {len(lines)} objects in '{annotation_path}'. Drawing boxes...")

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 9:
            print(f"Skipping malformed line: {line.strip()}")
            continue

        try:
            class_id = int(parts[0])
            coords = np.array([float(p) for p in parts[1:]])
            normalized_points = coords.reshape(4, 2)
            pixel_points = (normalized_points * np.array([img_width, img_height])).astype(np.int32)
            box_color = colors.get(class_id, default_color)

            cv2.polylines(
                image,
                [pixel_points],
                isClosed=True,
                color=box_color,
                thickness=box_thickness
            )
        except ValueError:
            print(f"Could not parse line, skipping: {line.strip()}")
            continue

    cv2.imwrite(output_path, image)
    print(f"\nSuccessfully drew all bounding boxes.")
    print(f"Output image saved to: '{output_path}'")

if __name__ == "__main__":
    draw_bounding_boxes()
