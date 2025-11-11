import cv2
import numpy as np
from typing import List, Tuple, Optional


class CardExtractor:
    def __init__(self, target_class: int = 0, confidence_threshold: float = 0.5,
                 field_split_ratio: float = 0.5, enable_field_rotation: bool = True,
                 exclude_top_ratio: float = 0.0, exclude_bottom_ratio: float = 0.0,
                 include_face_down: bool = True):
        # Class 0 = face-up cards
        self.target_class = target_class
        self.face_down_class = 1
        self.include_face_down = include_face_down
        self.confidence_threshold = confidence_threshold
        self.field_split_ratio = field_split_ratio
        self.enable_field_rotation = enable_field_rotation
        self.exclude_top_ratio = exclude_top_ratio
        self.exclude_bottom_ratio = exclude_bottom_ratio

    def extract_cards_from_detections(self, image: np.ndarray, results) -> List[Tuple[np.ndarray, float, np.ndarray, int]]:
        # Returns: (card_image, confidence, box_points, class_id)
        extracted_cards = []

        if results.obb is None:
            return extracted_cards

        # Loop through all detected cards
        for i, det in enumerate(results.obb.xywhr):
            class_id = int(results.obb.cls[i])
            confidence = float(results.obb.conf[i])

            is_face_up = (class_id == self.target_class)
            is_face_down = (class_id == self.face_down_class and self.include_face_down)

            # Filter by confidence and card type
            if (is_face_up or is_face_down) and confidence > self.confidence_threshold:
                center_x, center_y, width, height, angle_rad = det.cpu().numpy()
                angle_deg = np.rad2deg(angle_rad)

                # Skip if in exclusion zones
                if self._is_card_in_exclusion_zone(center_y, image.shape[0]):
                    continue

                # Get bounding box corners
                box_points = cv2.boxPoints(((center_x, center_y), (width, height), angle_deg))
                box_points = box_points.astype(int)

                # Extract and rotate the card
                extracted_card = self._extract_and_rotate_card(image, box_points, width, height, center_x, center_y)

                if extracted_card is not None:
                    extracted_cards.append((extracted_card, confidence, box_points, class_id))

        return extracted_cards

    def _extract_and_rotate_card(self, image: np.ndarray, box_points: np.ndarray,
                                width: float, height: float, center_x: float, center_y: float) -> Optional[np.ndarray]:
        try:
            crop_width = int(round(width))
            crop_height = int(round(height))

            # Destination points for perspective transform
            dst_pts = np.array([
                [0, crop_height - 1],
                [0, 0],
                [crop_width - 1, 0],
                [crop_width - 1, crop_height - 1]
            ], dtype="float32")

            # Apply perspective transform to straighten the card
            M = cv2.getPerspectiveTransform(box_points.astype("float32"), dst_pts)
            warped = cv2.warpPerspective(image, M, (crop_width, crop_height))

            # Rotate cards based on field position
            if self.enable_field_rotation:
                warped = self._apply_field_aware_rotation(warped, center_y, image.shape[0])
            else:
                # Default rotation if card is horizontal
                if warped.shape[1] > warped.shape[0]:
                    warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

            return warped

        except Exception as e:
            print(f"Error extracting card: {e}")
            return None

    def _apply_field_aware_rotation(self, warped: np.ndarray, center_y: float, frame_height: int) -> np.ndarray:
        field_split_y = frame_height * self.field_split_ratio
        card_is_in_top_field = center_y < field_split_y

        if card_is_in_top_field:
            # Top field cards are upside down
            if warped.shape[1] > warped.shape[0]:
                warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                warped = cv2.rotate(warped, cv2.ROTATE_180)
        else:
            # Bottom field cards are not upside down
            if warped.shape[1] > warped.shape[0]:
                warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

        return warped

    def _is_card_in_exclusion_zone(self, center_y: float, frame_height: int) -> bool:
        # Check if card is in excluded regions
        top_boundary = frame_height * self.exclude_top_ratio
        bottom_boundary = frame_height * (1.0 - self.exclude_bottom_ratio)
        return center_y < top_boundary or center_y > bottom_boundary

    def annotate_detections(self, image: np.ndarray, extracted_cards: List[Tuple[np.ndarray, float, np.ndarray, int]],
                          card_names: Optional[List[str]] = None) -> np.ndarray:
        # Draw boxes and labels on the image
        annotated_image = image.copy()

        for i, (_, confidence, box_points, class_id) in enumerate(extracted_cards):
            cv2.polylines(annotated_image, [box_points], isClosed=True, color=(0, 255, 0), thickness=2)

            # Prepare label with card name if available
            label = f"Card: {confidence:.2f}"
            if card_names and i < len(card_names):
                label = f"{card_names[i]}: {confidence:.2f}"

            label_pos = (int(box_points[0][0]), int(box_points[0][1]) - 10)
            cv2.putText(annotated_image, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 2)

        return annotated_image