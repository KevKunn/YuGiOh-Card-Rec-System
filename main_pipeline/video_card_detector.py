import cv2
import numpy as np
import time
import threading
from queue import Queue, Empty
from typing import List, Tuple
from ultralytics import YOLO

from card_extractor import CardExtractor
from card_classifier_dinov2 import CardClassifier as CardClassifierDINOv2
from card_classifier_beit import CardClassifier as CardClassifierBEiT
from video_display import VideoDisplay
from game_state_tracker import GameStateTracker


class VideoCardDetector:
    def __init__(self, yolo_model_path: str = "yolo_weights/best.pt",
                 faiss_index_path: str = "FAISS_index/vector-giant-enhanced-original.index",
                 filenames_path: str = "FAISS_index/image_filenames-giant-enhanced-original.json",
                 card_mapping_path: str = "card_id_name_mapping.json",
                 frame_skip: int = 30,
                 yolo_confidence: float = 0.5,
                 classification_k: int = 3,
                 display_names: bool = True,
                 field_split_ratio: float = 0.5,
                 enable_field_rotation: bool = True,
                 show_field_split: bool = False,
                 exclude_top_ratio: float = 0.0,
                 exclude_bottom_ratio: float = 0.0,
                 show_exclusion_areas: bool = False,
                 enable_game_state: bool = False,
                 game_state_log_interval: float = 2.0,
                 classifier_type: str = 'dinov2',
                 dinov2_model_key: str = 'giant',
                 hide_scores: bool = False):

        self.frame_skip = frame_skip
        self.yolo_confidence = yolo_confidence
        self.classification_k = classification_k
        self.frame_count = 0
        self.running = False
        self.enable_game_state = enable_game_state

        # Threading for parallel processing
        self.frame_queue = Queue(maxsize=5)
        self.result_queue = Queue(maxsize=5)
        self.processing_thread = None

        # Stabilization parameters
        self.stable_detections = []
        self.stable_classifications = []
        self.stable_detection_times = []
        self.detection_history = []
        self.max_history = 5
        self.stability_threshold = 50
        self.min_confidence_for_stability = 0.3
        self.smoothing_factor = 0.7
        self.detection_timeout = 3.0

        # Load YOLO model
        print("Initializing YOLO model...")
        self.yolo_model = YOLO(yolo_model_path)

        # Initialize card extractor
        print("Initializing card extractor...")
        self.card_extractor = CardExtractor(
            confidence_threshold=yolo_confidence,
            field_split_ratio=field_split_ratio,
            enable_field_rotation=enable_field_rotation,
            exclude_top_ratio=exclude_top_ratio,
            exclude_bottom_ratio=exclude_bottom_ratio
        )

        # Initialize classifier (DINOv2 or BEiT)
        print("Initializing card classifier...")
        if classifier_type == 'dinov2':
            self.card_classifier = CardClassifierDINOv2(
                model_key=dinov2_model_key,
                faiss_index_path=faiss_index_path if faiss_index_path != "FAISS_index/vector-giant-enhanced-original.index" else None,
                filenames_path=filenames_path if filenames_path != "FAISS_index/image_filenames-giant-enhanced-original.json" else None,
                card_mapping_path=card_mapping_path,
                display_names=display_names
            )
        elif classifier_type in ['beit-base', 'beit-large']:
            model_key = 'base' if classifier_type == 'beit-base' else 'large'
            self.card_classifier = CardClassifierBEiT(
                model_key=model_key,
                card_mapping_path=card_mapping_path,
                display_names=display_names
            )
        else:
            raise ValueError(f"Unknown classifier_type: {classifier_type}")

        # Initialize display
        print("Initializing video display...")
        self.video_display = VideoDisplay(
            field_split_ratio=field_split_ratio,
            show_field_split=show_field_split,
            exclude_top_ratio=exclude_top_ratio,
            exclude_bottom_ratio=exclude_bottom_ratio,
            show_exclusion_areas=show_exclusion_areas,
            hide_scores=hide_scores
        )

        # Optional game state tracker
        self.game_state_tracker = None
        if self.enable_game_state:
            self.game_state_tracker = GameStateTracker(
                field_split_ratio=field_split_ratio,
                log_interval=game_state_log_interval
            )

        print("Video card detector initialized!")

    def configure_stabilization(self, stability_threshold: float = 50, smoothing_factor: float = 0.3,
                              min_confidence: float = 0.3, detection_timeout: float = 3.0):
        # Configure detection stabilization to reduce flickering
        self.stability_threshold = stability_threshold
        self.smoothing_factor = smoothing_factor
        self.min_confidence_for_stability = min_confidence
        self.detection_timeout = detection_timeout

    def process_video(self, video_source: str = 0, save_output: bool = False,
                     output_path: str = "output_video.mp4", save_video_only: bool = False):

        # Open video source
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_source}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video properties: {width}x{height} @ {fps} FPS")

        # Setup video writer if saving
        video_writer = None
        if save_output:
            codecs = ['mp4v', 'XVID', 'H264']

            if save_video_only:
                main_width = self.video_display.display_width - self.video_display.results_panel_width
                scale = main_width / width
                output_dimensions = (int(width * scale), int(height * scale))
            else:
                output_dimensions = (self.video_display.display_width, height)

            # Try different codecs
            for codec in codecs:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    video_writer = cv2.VideoWriter(output_path, fourcc, fps, output_dimensions)
                    if video_writer.isOpened():
                        print(f"Video writer initialized with codec: {codec}")
                        break
                    else:
                        video_writer.release()
                        video_writer = None
                except Exception as e:
                    if video_writer:
                        video_writer.release()
                        video_writer = None

            if video_writer is None:
                print("Warning: Could not initialize video writer")
                save_output = False

        # Start processing thread
        self.running = True
        self.processing_thread = threading.Thread(target=self._processing_worker)
        self.processing_thread.start()

        try:
            display_frame = None
            frame_delay = 1.0 / fps if isinstance(video_source, str) and fps > 0 else 0
            last_frame_time = time.time()

            while True:
                # Handle pause
                if self.video_display.is_paused and display_frame is not None:
                    if not self.video_display.show_frame(display_frame):
                        break
                    time.sleep(0.05)
                    continue

                # Read frame
                ret, frame = cap.read()
                if not ret:
                    if isinstance(video_source, str):
                        break
                    else:
                        print("Failed to read frame")
                        time.sleep(0.1)
                        continue

                self.frame_count += 1

                # Queue frame for processing
                if self.frame_count % self.frame_skip == 0:
                    if not self.frame_queue.full():
                        self.frame_queue.put((frame.copy(), self.frame_count))

                # Get latest results
                extracted_cards, classifications = self._get_latest_results()

                # Update game state
                if self.game_state_tracker:
                    state_changed = self.game_state_tracker.update_game_state(
                        extracted_cards, classifications, frame.shape[0]
                    )
                    if state_changed:
                        self.game_state_tracker.log_game_state_change()

                # Create display frame
                display_frame = self.video_display.create_display_frame(
                    frame, extracted_cards, classifications
                )

                if not self.video_display.show_frame(display_frame):
                    break

                # Save frame to video
                if video_writer is not None and not self.video_display.is_paused:
                    if save_video_only:
                        video_only_frame = self.video_display.create_video_only_frame(
                            frame, extracted_cards, classifications
                        )
                        video_writer.write(video_only_frame)
                    else:
                        video_writer.write(display_frame)

                # Control playback speed for video files
                if frame_delay > 0:
                    current_time = time.time()
                    elapsed = current_time - last_frame_time
                    sleep_time = frame_delay - elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    last_frame_time = time.time()

        except KeyboardInterrupt:
            print("Interrupted")

        finally:
            # Clean up
            self.running = False
            if self.processing_thread and self.processing_thread.is_alive():
                self.processing_thread.join(timeout=2.0)

            cap.release()
            if video_writer is not None:
                video_writer.release()
            self.video_display.cleanup()

        print("Video processing completed")

    def _processing_worker(self):
        # Background thread for processing frames
        while self.running:
            try:
                frame, frame_num = self.frame_queue.get(timeout=0.1)

                start_time = time.time()
                extracted_cards, classifications = self._process_frame(frame)
                processing_time = time.time() - start_time

                # Put results in queue
                if not self.result_queue.full():
                    self.result_queue.put((extracted_cards, classifications, frame_num, processing_time))
                else:
                    # Replace old result with new one
                    try:
                        self.result_queue.get_nowait()
                        self.result_queue.put((extracted_cards, classifications, frame_num, processing_time))
                    except Empty:
                        pass

            except Empty:
                continue
            except Exception as e:
                print(f"Error in processing worker: {e}")

    def _process_frame(self, frame: np.ndarray) -> Tuple[List, List]:
        # Run detection and classification on a single frame
        try:
            # YOLO detection
            results = self.yolo_model(frame, verbose=False)[0]
            extracted_cards = self.card_extractor.extract_cards_from_detections(frame, results)

            # Classify face-up cards only
            classifications = []
            if extracted_cards:
                face_up_indices = []
                face_up_images = []
                for i, (card_image, _, _, class_id) in enumerate(extracted_cards):
                    if class_id == 0:
                        face_up_indices.append(i)
                        face_up_images.append(card_image)

                if face_up_images:
                    face_up_classifications = self.card_classifier.classify_cards(face_up_images, self.classification_k)
                else:
                    face_up_classifications = []

                # Build full list with None for face-down cards
                classifications = [None] * len(extracted_cards)
                for idx, classification in zip(face_up_indices, face_up_classifications):
                    classifications[idx] = classification

            return extracted_cards, classifications

        except Exception as e:
            print(f"Error processing frame: {e}")
            return [], []

    def _get_latest_results(self) -> Tuple[List, List]:
        # Get most recent results from the processing queue
        try:
            latest_result = None
            while True:
                try:
                    extracted_cards, classifications, frame_num, processing_time = self.result_queue.get_nowait()
                    latest_result = (extracted_cards, classifications)
                except Empty:
                    break

            if latest_result is not None:
                extracted_cards, classifications = latest_result
                stabilized_cards, stabilized_classifications = self._stabilize_detections(extracted_cards, classifications)
                return stabilized_cards, stabilized_classifications
            else:
                return self.stable_detections, self.stable_classifications

        except UnboundLocalError:
            return [], []

    def _stabilize_detections(self, new_detections: List, new_classifications: List = None) -> Tuple[List, List]:
        # Stabilize detections over time to reduce flickering
        current_time = time.time()
        if self.detection_timeout > 0:
            self._remove_expired_detections(current_time)

        if not new_detections:
            return self.stable_detections, self.stable_classifications

        self.detection_history.append(new_detections)
        if len(self.detection_history) > self.max_history:
            self.detection_history.pop(0)

        # Match new detections with stable ones
        stabilized_detections = []
        stabilized_classifications = []
        stabilized_times = []
        used_stable_indices = set()

        for i, (new_card_image, new_confidence, new_box_points, new_class_id) in enumerate(new_detections):
            best_match_idx = None
            best_distance = float('inf')

            # Try to match with existing stable detections
            for j, (stable_card_image, stable_confidence, stable_box_points, stable_class_id) in enumerate(self.stable_detections):
                if j in used_stable_indices or new_class_id != stable_class_id:
                    continue

                # Calculate distance between centers
                new_center = np.mean(new_box_points, axis=0)
                stable_center = np.mean(stable_box_points, axis=0)
                distance = np.linalg.norm(new_center - stable_center)

                if distance < best_distance and distance < self.stability_threshold:
                    best_distance = distance
                    best_match_idx = j

            if best_match_idx is not None:
                # Matched with existing detection - smooth the transition
                used_stable_indices.add(best_match_idx)
                _, stable_confidence, stable_box_points, stable_class_id = self.stable_detections[best_match_idx]

                # Adaptive smoothing based on movement
                base_alpha = self.smoothing_factor
                movement_factor = min(best_distance / self.stability_threshold, 1.0)
                alpha = base_alpha + (1 - base_alpha) * movement_factor

                smoothed_points = alpha * new_box_points + (1 - alpha) * stable_box_points
                smoothed_confidence = alpha * new_confidence + (1 - alpha) * stable_confidence
                stabilized_detections.append((new_card_image, smoothed_confidence, smoothed_points, new_class_id))
                stabilized_times.append(current_time)

                # Keep classification
                if new_classifications and i < len(new_classifications) and new_classifications[i]:
                    stabilized_classifications.append(new_classifications[i])
                elif best_match_idx < len(self.stable_classifications):
                    stabilized_classifications.append(self.stable_classifications[best_match_idx])
                else:
                    stabilized_classifications.append(None)

            else:
                # New detection
                if new_confidence > self.min_confidence_for_stability:
                    stabilized_detections.append((new_card_image, new_confidence, new_box_points, new_class_id))
                    stabilized_times.append(current_time)
                    if new_classifications and i < len(new_classifications):
                        stabilized_classifications.append(new_classifications[i])
                    else:
                        stabilized_classifications.append(None)

        self.stable_detections = stabilized_detections
        self.stable_classifications = stabilized_classifications
        self.stable_detection_times = stabilized_times
        return stabilized_detections, stabilized_classifications

    def _remove_expired_detections(self, current_time: float):
        # Remove detections that haven't been seen recently
        if not self.stable_detections or self.detection_timeout <= 0:
            return

        valid_indices = []
        for i, timestamp in enumerate(self.stable_detection_times):
            if current_time - timestamp <= self.detection_timeout:
                valid_indices.append(i)

        self.stable_detections = [self.stable_detections[i] for i in valid_indices]
        self.stable_classifications = [self.stable_classifications[i] for i in valid_indices] if self.stable_classifications else []
        self.stable_detection_times = [self.stable_detection_times[i] for i in valid_indices]

    def process_single_image(self, image_path: str, output_path: str = None,
                            save_extracted_cards: bool = False, extracted_cards_dir: str = "extracted_cards"):

        # Load and process a single image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        print(f"Processing image: {image_path}")

        extracted_cards, classifications = self._process_frame(image)

        # Print results
        print(f"Found {len(extracted_cards)} cards")
        for i, (_, confidence, _, class_id) in enumerate(extracted_cards):
            card_type = "face-up" if class_id == 0 else "face-down"
            print(f"  Card {i+1}: confidence={confidence:.3f}, type={card_type}")
            if i < len(classifications) and classifications[i]:
                best_match = classifications[i][0]
                print(f"    Best match: {best_match[0]} (similarity: {best_match[1]:.3f})")

        # Update game state
        if self.game_state_tracker:
            self.game_state_tracker.update_game_state(extracted_cards, classifications, image.shape[0])
            print("\n" + "="*80)
            print("GAME STATE REPORT")
            print("="*80)
            print(self.game_state_tracker.get_game_state_text())
            print("="*80 + "\n")

        # Save extracted cards
        if save_extracted_cards and extracted_cards:
            import os
            os.makedirs(extracted_cards_dir, exist_ok=True)
            base_filename = os.path.splitext(os.path.basename(image_path))[0]

            for i, (card_image, confidence, _, class_id) in enumerate(extracted_cards):
                card_type = "faceup" if class_id == 0 else "facedown"
                card_filename = f"{base_filename}_card_{i+1}_{card_type}.png"
                card_path = os.path.join(extracted_cards_dir, card_filename)
                cv2.imwrite(card_path, card_image)

            print(f"Saved {len(extracted_cards)} extracted cards to: {extracted_cards_dir}/")

        # Display result
        display_frame = self.video_display.create_display_frame(
            image, extracted_cards, classifications
        )

        print("Close window to continue...")
        while self.video_display.show_frame(display_frame):
            pass

        if output_path:
            cv2.imwrite(output_path, display_frame)
            print(f"Saved result to: {output_path}")

    def get_stats(self) -> dict:
        # Get processing statistics
        stats = {
            'frame_count': self.frame_count,
            'frames_processed': self.frame_count // self.frame_skip,
            'frame_skip': self.frame_skip,
        }

        if self.game_state_tracker:
            game_stats = self.game_state_tracker.get_statistics()
            stats.update({
                'game_state_enabled': True,
                'game_state': game_stats
            })
        else:
            stats['game_state_enabled'] = False

        return stats