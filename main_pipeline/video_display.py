import cv2
import numpy as np
from typing import List, Tuple
import time


class VideoDisplay:
    def __init__(self, window_name: str = "Yu-Gi-Oh Card Detection", display_width: int = 1200,
                 field_split_ratio: float = 0.5, show_field_split: bool = False,
                 exclude_top_ratio: float = 0.0, exclude_bottom_ratio: float = 0.0,
                 show_exclusion_areas: bool = False, hide_scores: bool = False):

        self.window_name = window_name
        self.display_width = display_width
        self.results_panel_width = 400
        self.field_split_ratio = field_split_ratio
        self.show_field_split = show_field_split
        self.exclude_top_ratio = exclude_top_ratio
        self.exclude_bottom_ratio = exclude_bottom_ratio
        self.show_exclusion_areas = show_exclusion_areas
        self.hide_scores = hide_scores
        self.last_fps_time = time.time()
        self.fps_counter = 0
        self.current_fps = 0.0
        self.is_paused = False

        # Color palette
        self.colors = {
            'text': (255, 255, 255),
            'background': (0, 0, 0),
            'panel_bg': (40, 40, 40),
            'highlight': (0, 255, 255),
            'pause_overlay': (255, 0, 0),
            'field_split': (255, 255, 0),
            'exclusion_zone': (0, 0, 255),
            'exclusion_overlay': (0, 0, 128)
        }

        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

    def create_display_frame(self, frame: np.ndarray, extracted_cards: List, classifications: List = None) -> np.ndarray:
        # Create main display frame with annotations
        original_height, original_width = frame.shape[:2]

        # Scale to fit display
        max_height = 1000
        scale_by_width = self.display_width / original_width
        scale_by_height = max_height / original_height
        scale = min(scale_by_width, scale_by_height)

        new_width = int(original_width * scale)
        new_height = int(original_height * scale)

        display_frame = cv2.resize(frame, (new_width, new_height))
        annotated_frame = self._annotate_detections(display_frame, extracted_cards, classifications, scale)

        self._update_fps()
        annotated_frame = self._add_fps_counter(annotated_frame)

        return annotated_frame

    def create_video_only_frame(self, frame: np.ndarray, extracted_cards: List, classifications: List = None) -> np.ndarray:
        # Create frame without results panel for saving
        original_height, original_width = frame.shape[:2]
        main_width = self.display_width - self.results_panel_width
        scale = main_width / original_width

        display_frame = self._resize_frame(frame)
        annotated_frame = self._annotate_detections(display_frame, extracted_cards, classifications, scale)

        self._update_fps()
        annotated_frame = self._add_fps_counter(annotated_frame)

        return annotated_frame

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        # Resize frame to fit display
        height, width = frame.shape[:2]
        main_width = self.display_width - self.results_panel_width
        scale = main_width / width
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(frame, (new_width, new_height))

    def _annotate_detections(self, frame: np.ndarray, extracted_cards: List, classifications: List = None, scale_factor: float = 1.0) -> np.ndarray:
        # Draw bounding boxes and labels on frame
        annotated_frame = frame.copy()

        for i, (_, confidence, box_points, class_id) in enumerate(extracted_cards):
            scaled_points = (box_points * scale_factor).astype(int)

            # Blue for face-up, red for face-down
            if class_id == 0:
                box_color = (255, 0, 0)
            else:
                box_color = (0, 0, 255)

            cv2.polylines(annotated_frame, [scaled_points], isClosed=True, color=box_color, thickness=3)

            # Build label
            label_lines = []

            if not self.hide_scores:
                label_lines.append(f"Detection {i+1}")
                label_lines.append(f"Conf: {confidence:.2f}")

            # Add classification for face-up cards
            if class_id == 0 and classifications and i < len(classifications) and classifications[i]:
                best_match = classifications[i][0]
                card_name = best_match[0]
                similarity = best_match[1]

                # Truncate long names
                display_name = card_name if len(card_name) <= 20 else card_name[:17] + "..."
                label_lines.append(f"{display_name}")
                if not self.hide_scores:
                    label_lines.append(f"Sim: {similarity:.3f}")
            elif class_id == 1:
                label_lines.append("[Face-down]")

            label_pos = (int(scaled_points[0][0]), int(scaled_points[0][1]) - 10)
            self._draw_multiline_text(annotated_frame, label_lines, label_pos)

        # Draw field split line if enabled
        if self.show_field_split:
            self._draw_field_split_line(annotated_frame, scale_factor)

        # Draw exclusion zones if enabled
        if self.show_exclusion_areas:
            self._draw_exclusion_zones(annotated_frame, scale_factor)

        return annotated_frame

    def _create_results_panel(self, extracted_cards: List, classifications: List = None) -> np.ndarray:
        # Create side panel with detection results
        base_height = 100
        if not extracted_cards:
            panel_height = 600
        else:
            pixels_per_card = 150
            cards_height = len(extracted_cards) * pixels_per_card
            panel_height = max(600, base_height + cards_height)

        panel = np.full((panel_height, self.results_panel_width, 3), self.colors['panel_bg'], dtype=np.uint8)

        # Title
        cv2.putText(panel, "Detection Results", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors['text'], 2)

        y_offset = 60
        line_height = 25

        if not extracted_cards:
            cv2.putText(panel, "No cards detected", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
            return panel

        # List results for each card
        for i, (card_image, confidence, _, class_id) in enumerate(extracted_cards):
            card_type_str = "Face-up" if class_id == 0 else "Face-down"
            header = f"Card {i+1} ({card_type_str}, Conf: {confidence:.2f})"
            cv2.putText(panel, header, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['highlight'], 2)
            y_offset += line_height

            # Show top matches for face-up cards
            if class_id == 0 and classifications and i < len(classifications) and classifications[i]:
                for j, (card_name, similarity) in enumerate(classifications[i][:3]):
                    display_name = card_name if len(card_name) <= 25 else card_name[:22] + "..."
                    match_text = f"  {j+1}. {display_name}"
                    sim_text = f"     Sim: {similarity:.3f}"

                    cv2.putText(panel, match_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
                    y_offset += line_height - 5

                    cv2.putText(panel, sim_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['text'], 1)
                    y_offset += line_height - 5

                # Show thumbnail of card
                if card_image is not None:
                    thumb_size = 80
                    thumb = cv2.resize(card_image, (thumb_size, thumb_size))
                    if y_offset + thumb_size < panel_height:
                        panel[y_offset:y_offset+thumb_size, 10:10+thumb_size] = thumb
                        y_offset += thumb_size + 10

            elif class_id == 1:
                cv2.putText(panel, "  [Face-down card]", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
                y_offset += line_height

            y_offset += 10

        return panel

    def _combine_frame_and_panel(self, frame: np.ndarray, panel: np.ndarray) -> np.ndarray:
        # Combine video frame and results panel side by side
        frame_height, frame_width = frame.shape[:2]
        panel_height, panel_width = panel.shape[:2]

        target_height = max(frame_height, panel_height)

        # Extend frame if needed
        if frame_height < target_height:
            extended_frame = np.zeros((target_height, frame_width, 3), dtype=np.uint8)
            extended_frame[:frame_height] = frame
            frame = extended_frame

        # Extend panel if needed
        if panel_height < target_height:
            extended_panel = np.full((target_height, panel_width, 3), self.colors['panel_bg'], dtype=np.uint8)
            extended_panel[:panel_height] = panel
            panel = extended_panel

        combined = np.hstack([frame, panel])
        return combined

    def _draw_multiline_text(self, image: np.ndarray, lines: List[str], start_pos: Tuple[int, int]):
        # Draw multiple lines of text with background
        x, y = start_pos
        line_height = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        for line in lines:
            # Background rectangle for readability
            text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
            cv2.rectangle(image, (x-2, y-15), (x + text_size[0] + 2, y + 5), self.colors['background'], -1)

            cv2.putText(image, line, (x, y), font, font_scale, self.colors['text'], thickness)
            y += line_height

    def _draw_field_split_line(self, frame: np.ndarray, scale_factor: float):
        # Draw line separating player fields
        scaled_height = frame.shape[0]
        original_height = int(scaled_height / scale_factor)
        split_y_original = original_height * self.field_split_ratio
        split_y_scaled = int(split_y_original * scale_factor)
        frame_width = frame.shape[1]

        cv2.line(frame, (0, split_y_scaled), (frame_width, split_y_scaled), self.colors['field_split'], thickness=3)

        # Labels for top and bottom fields
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        # Top field label
        top_label = "TOP FIELD (Player B)"
        top_text_size = cv2.getTextSize(top_label, font, font_scale, thickness)[0]
        top_x = (frame_width - top_text_size[0]) // 2
        top_y = max(30, split_y_scaled - 20)

        cv2.rectangle(frame, (top_x - 5, top_y - 20), (top_x + top_text_size[0] + 5, top_y + 5), self.colors['background'], -1)
        cv2.putText(frame, top_label, (top_x, top_y), font, font_scale, self.colors['field_split'], thickness)

        # Bottom field label
        bottom_label = "BOTTOM FIELD (Player A)"
        bottom_text_size = cv2.getTextSize(bottom_label, font, font_scale, thickness)[0]
        bottom_x = (frame_width - bottom_text_size[0]) // 2
        bottom_y = min(frame.shape[0] - 10, split_y_scaled + 40)

        cv2.rectangle(frame, (bottom_x - 5, bottom_y - 20), (bottom_x + bottom_text_size[0] + 5, bottom_y + 5), self.colors['background'], -1)
        cv2.putText(frame, bottom_label, (bottom_x, bottom_y), font, font_scale, self.colors['field_split'], thickness)

    def _draw_exclusion_zones(self, frame: np.ndarray, scale_factor: float):
        # Draw exclusion zones where cards are ignored
        frame_height, frame_width = frame.shape[:2]
        original_height = int(frame_height / scale_factor)

        top_boundary = int(original_height * self.exclude_top_ratio * scale_factor)
        bottom_boundary = int(original_height * (1.0 - self.exclude_bottom_ratio) * scale_factor)

        overlay = frame.copy()

        # Top exclusion zone
        if self.exclude_top_ratio > 0:
            cv2.rectangle(overlay, (0, 0), (frame_width, top_boundary), self.colors['exclusion_overlay'], -1)
            cv2.line(frame, (0, top_boundary), (frame_width, top_boundary), self.colors['exclusion_zone'], thickness=3)

        # Bottom exclusion zone
        if self.exclude_bottom_ratio > 0:
            cv2.rectangle(overlay, (0, bottom_boundary), (frame_width, frame_height), self.colors['exclusion_overlay'], -1)
            cv2.line(frame, (0, bottom_boundary), (frame_width, bottom_boundary), self.colors['exclusion_zone'], thickness=3)

        # Apply semi-transparent overlay
        alpha = 0.3
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        # Top zone label
        if self.exclude_top_ratio > 0:
            top_label = f"EXCLUSION ZONE - TOP {self.exclude_top_ratio*100:.0f}%"
            top_text_size = cv2.getTextSize(top_label, font, font_scale, thickness)[0]
            top_x = (frame_width - top_text_size[0]) // 2
            top_y = max(25, top_boundary // 2)

            cv2.rectangle(frame, (top_x - 5, top_y - 20), (top_x + top_text_size[0] + 5, top_y + 5), self.colors['background'], -1)
            cv2.putText(frame, top_label, (top_x, top_y), font, font_scale, self.colors['exclusion_zone'], thickness)

        # Bottom zone label
        if self.exclude_bottom_ratio > 0:
            bottom_label = f"EXCLUSION ZONE - BOTTOM {self.exclude_bottom_ratio*100:.0f}%"
            bottom_text_size = cv2.getTextSize(bottom_label, font, font_scale, thickness)[0]
            bottom_x = (frame_width - bottom_text_size[0]) // 2
            bottom_y = min(frame_height - 10, bottom_boundary + (frame_height - bottom_boundary) // 2)

            cv2.rectangle(frame, (bottom_x - 5, bottom_y - 20), (bottom_x + bottom_text_size[0] + 5, bottom_y + 5), self.colors['background'], -1)
            cv2.putText(frame, bottom_label, (bottom_x, bottom_y), font, font_scale, self.colors['exclusion_zone'], thickness)

    def _update_fps(self):
        # Calculate FPS
        self.fps_counter += 1
        current_time = time.time()

        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time

    def _add_fps_counter(self, frame: np.ndarray) -> np.ndarray:
        # Display FPS in corner
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(frame, fps_text, (frame.shape[1] - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['highlight'], 2)
        return frame

    def _add_pause_overlay(self, frame: np.ndarray):
        # Show pause overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), self.colors['pause_overlay'], -1)
        alpha = 0.3
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # "PAUSED" text
        text = "PAUSED"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 3
        thickness = 4

        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = (frame.shape[0] + text_size[1]) // 2

        cv2.putText(frame, text, (text_x, text_y), font, font_scale, self.colors['text'], thickness)

        # Instructions
        instruction = "Press SPACE or 'p' to resume"
        small_font_scale = 1
        small_thickness = 2
        small_text_size = cv2.getTextSize(instruction, font, small_font_scale, small_thickness)[0]
        small_text_x = (frame.shape[1] - small_text_size[0]) // 2
        small_text_y = text_y + 60

        cv2.putText(frame, instruction, (small_text_x, small_text_y), font, small_font_scale, self.colors['text'], small_thickness)

    def show_frame(self, frame: np.ndarray) -> bool:
        # Display frame and handle keyboard input
        display_frame = frame.copy()
        if self.is_paused:
            self._add_pause_overlay(display_frame)

        cv2.imshow(self.window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        # Toggle pause with space or 'p'
        if key == ord(' ') or key == ord('p'):
            self.is_paused = not self.is_paused

        # check if window is still open
        try:
            window_visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

        return window_visible

    def cleanup(self):
        cv2.destroyAllWindows()