import argparse
import os
import sys

from sympy import true
from video_card_detector import VideoCardDetector


def main():
    parser = argparse.ArgumentParser(description="Yu-Gi-Oh Card Detection in Video")

    # Video source
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")

    # Model paths
    parser.add_argument("--yolo-model", type=str, default="yolo_weights/best.pt")
    parser.add_argument("--classifier", type=str, default="dinov2",
                       choices=["dinov2", "beit-base", "beit-large"])
    parser.add_argument("--dinov2-model", type=str, default="giant",
                       choices=["small", "base", "large", "giant"])
    parser.add_argument("--faiss-index", type=str, default="FAISS_index/vector-giant-enhanced-original.index")
    parser.add_argument("--filenames", type=str, default="FAISS_index/image_filenames-giant-enhanced-original.json")

    # Processing parameters
    parser.add_argument("--frame-skip", type=int, default=30)
    parser.add_argument("--yolo-confidence", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=3)

    # Display options
    parser.add_argument("--display-names", action="store_true", default=True)
    parser.add_argument("--display-ids", action="store_true")
    parser.add_argument("--card-mapping", type=str, default="card_id_name_mapping.json")
    parser.add_argument("--hide-scores", action="store_true", default=True)

    # Field detection
    parser.add_argument("--field-split-ratio", type=float, default=0.52)
    parser.add_argument("--disable-field-rotation", action="store_true")
    parser.add_argument("--show-field-split", action="store_true", default=True)

    # Exclusion zones
    parser.add_argument("--exclude-top-ratio", type=float, default=0.13)
    parser.add_argument("--exclude-bottom-ratio", type=float, default=0.12)
    parser.add_argument("--show-exclusion-areas", action="store_true", default=True)
    parser.add_argument("--disable-exclusion", action="store_true")

    # Stabilization
    parser.add_argument("--stability-threshold", type=float, default=20)
    parser.add_argument("--smoothing-factor", type=float, default=0.93)
    parser.add_argument("--min-stability-confidence", type=float, default=0.3)
    parser.add_argument("--detection-timeout", type=float, default=3.0)

    # Output
    parser.add_argument("--save-output", action="store_true")
    parser.add_argument("--output-path", type=str, default="output_video.mp4")
    parser.add_argument("--save-video-only", action="store_true")

    # Game state
    parser.add_argument("--enable-game-state", action="store_true", default=True)
    parser.add_argument("--game-state-log-interval", type=float, default=2.0)

    # Single image mode
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image-output", type=str, default=None)
    parser.add_argument("--save-extracted-cards", action="store_true")
    parser.add_argument("--extracted-cards-dir", type=str, default="extracted_cards")

    args = parser.parse_args()

    # Check if model files exist
    if not os.path.exists(args.yolo_model):
        print(f"Error: YOLO model not found: {args.yolo_model}")
        return 1

    if args.classifier == 'dinov2':
        if args.faiss_index == "FAISS_index/vector-giant-enhanced-original.index":
            dinov2_index = f"FAISS_index/vector-{args.dinov2_model}-enhanced-original.index"
            dinov2_json = f"FAISS_index/image_filenames-{args.dinov2_model}-enhanced-original.json"
            if not os.path.exists(dinov2_index):
                print(f"Error: DINOv2 index not found: {dinov2_index}")
                return 1
            if not os.path.exists(dinov2_json):
                print(f"Error: DINOv2 filenames not found: {dinov2_json}")
                return 1
        else:
            if not os.path.exists(args.faiss_index):
                print(f"Error: FAISS index not found: {args.faiss_index}")
                return 1
            if not os.path.exists(args.filenames):
                print(f"Error: Filenames JSON not found: {args.filenames}")
                return 1

    display_names = not args.display_ids

    try:
        # Initialize detector
        print("Initializing Yu-Gi-Oh Card Detector...")
        detector = VideoCardDetector(
            yolo_model_path=args.yolo_model,
            faiss_index_path=args.faiss_index,
            filenames_path=args.filenames,
            card_mapping_path=args.card_mapping,
            frame_skip=args.frame_skip,
            yolo_confidence=args.yolo_confidence,
            classification_k=args.top_k,
            display_names=display_names,
            field_split_ratio=args.field_split_ratio,
            enable_field_rotation=not args.disable_field_rotation,
            show_field_split=args.show_field_split,
            exclude_top_ratio=args.exclude_top_ratio if not args.disable_exclusion else 0.0,
            exclude_bottom_ratio=args.exclude_bottom_ratio if not args.disable_exclusion else 0.0,
            show_exclusion_areas=args.show_exclusion_areas and not args.disable_exclusion,
            enable_game_state=args.enable_game_state,
            game_state_log_interval=args.game_state_log_interval,
            classifier_type=args.classifier,
            dinov2_model_key=args.dinov2_model,
            hide_scores=args.hide_scores
        )

        # Configure stabilization
        detector.configure_stabilization(
            stability_threshold=args.stability_threshold,
            smoothing_factor=args.smoothing_factor,
            min_confidence=args.min_stability_confidence,
            detection_timeout=args.detection_timeout
        )

        # Single image mode
        if args.image:
            if not os.path.exists(args.image):
                print(f"Error: Image not found: {args.image}")
                return 1

            print(f"Processing image: {args.image}")
            detector.process_single_image(args.image, args.image_output,
                                        save_extracted_cards=args.save_extracted_cards,
                                        extracted_cards_dir=args.extracted_cards_dir)
            return 0

        # Video mode
        video_source = args.video if args.video else args.camera

        if args.video and not os.path.exists(args.video):
            print(f"Error: Video file not found: {args.video}")
            return 1

        print(f"Starting video processing...")
        print(f"Classifier: {args.classifier.upper()}")
        if args.classifier == 'dinov2':
            print(f"DINOv2 model: {args.dinov2_model}")
        print(f"Video source: {'Camera ' + str(args.camera) if not args.video else args.video}")
        print(f"Frame skip: {args.frame_skip}")
        print("Controls: SPACE/'p' - Pause/Resume, Close window to quit")
        print("-" * 50)

        # Process video
        detector.process_video(
            video_source=video_source,
            save_output=args.save_output,
            output_path=args.output_path,
            save_video_only=args.save_video_only
        )

        # Print statistics
        stats = detector.get_stats()
        print("\nFinal Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        if args.save_output:
            print(f"\nOutput saved to: {args.output_path}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())