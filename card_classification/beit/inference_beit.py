import os
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from PIL import Image
import torch
from transformers import BeitForImageClassification, BeitImageProcessor
from torchvision import transforms


# BEiT classifier for Yu-Gi-Oh cards
class BeitCardClassifier:
    def __init__(
        self,
        model_path: str,
        config_dir: str,
        card_mapping_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        # Setup device
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load model
        print(f"Loading model from {model_path}")
        self.model = BeitForImageClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        # Load image processor
        self.processor = BeitImageProcessor.from_pretrained("microsoft/beit-base-patch16-224")

        # Load label mappings
        with open(os.path.join(config_dir, "id2label.json"), 'r') as f:
            self.id2label = json.load(f)
            self.id2label = {int(k): v for k, v in self.id2label.items()}

        with open(os.path.join(config_dir, "label2id.json"), 'r') as f:
            self.label2id = json.load(f)

        print(f"Loaded {len(self.id2label)} card classes")

        # Card ID to name mapping (optional)
        self.card_names = {}
        if card_mapping_path and os.path.exists(card_mapping_path):
            with open(card_mapping_path, 'r', encoding='utf-8') as f:
                self.card_names = json.load(f)

        # Standard preprocessing transforms
        image_size = self.processor.size.get("height", 224)
        self.transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
        ])

    def predict_single(self, image_path: str, k: int = 5) -> List[Tuple[str, str, float]]:
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)

        # Prepare inputs
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits

        # Get top-k predictions
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, k=min(k, len(self.id2label)))

        # Format results
        results = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            card_id = self.id2label[idx.item()]
            card_name = self.card_names.get(card_id, f"Unknown ({card_id})")
            confidence = prob.item()
            results.append((card_id, card_name, confidence))

        return results

    def predict_batch(
        self,
        image_paths: List[str],
        k: int = 5,
        batch_size: int = 32
    ) -> List[List[Tuple[str, str, float]]]:
        all_results = []

        # Process images in batches
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []

            # Load and preprocess batch
            for img_path in batch_paths:
                image = Image.open(img_path).convert('RGB')
                image = self.transform(image)
                batch_images.append(image)

            # Prepare batch inputs
            inputs = self.processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Forward pass
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            probs = torch.softmax(logits, dim=-1)

            # Extract top-k for each image in batch
            for j in range(len(batch_images)):
                top_probs, top_indices = torch.topk(probs[j], k=min(k, len(self.id2label)))

                results = []
                for prob, idx in zip(top_probs, top_indices):
                    card_id = self.id2label[idx.item()]
                    card_name = self.card_names.get(card_id, f"Unknown ({card_id})")
                    confidence = prob.item()
                    results.append((card_id, card_name, confidence))

                all_results.append(results)

        return all_results


def evaluate_on_validation(
    classifier: BeitCardClassifier,
    image_dir: str,
    k: int = 5
) -> dict:
    # Load validation images
    print(f"Evaluating images from: {image_dir}")

    image_paths = []
    for ext in ['*.jpg', '*.png', '*.jpeg']:
        image_paths.extend(Path(image_dir).glob(ext))
    image_paths = sorted(image_paths)
    print(f"Found {len(image_paths)} images")

    # Run batch prediction
    all_predictions = classifier.predict_batch([str(p) for p in image_paths], k=k)

    # Calculate accuracy metrics
    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    for img_path, predictions in zip(image_paths, all_predictions):
        gt_card_id = img_path.stem
        pred_card_ids = [pred[0] for pred in predictions]

        if gt_card_id == pred_card_ids[0]:
            top1_correct += 1
            top3_correct += 1
            top5_correct += 1
        elif gt_card_id in pred_card_ids[:3]:
            top3_correct += 1
            top5_correct += 1
        elif gt_card_id in pred_card_ids[:5]:
            top5_correct += 1

    # Compute final metrics
    total = len(image_paths)
    results = {
        "total_images": total,
        "top1_accuracy": top1_correct / total,
        "top3_accuracy": top3_correct / total,
        "top5_accuracy": top5_correct / total if k >= 5 else None,
    }

    print(f"\nTotal images: {results['total_images']}")
    print(f"Top-1 Accuracy: {results['top1_accuracy']*100:.2f}%")
    print(f"Top-3 Accuracy: {results['top3_accuracy']*100:.2f}%")
    if results['top5_accuracy'] is not None:
        print(f"Top-5 Accuracy: {results['top5_accuracy']*100:.2f}%")

    return results


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="BEiT Inference for Yu-Gi-Oh! Cards")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config_dir", type=str, required=True)
    parser.add_argument("--card_mapping", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])

    args = parser.parse_args()

    # Initialize classifier
    classifier = BeitCardClassifier(
        model_path=args.model_path,
        config_dir=args.config_dir,
        card_mapping_path=args.card_mapping,
        device=args.device
    )

    # Single image mode
    if args.image:
        print(f"\nClassifying: {args.image}")
        predictions = classifier.predict_single(args.image, k=args.top_k)

        print("\nPredictions:")
        for i, (card_id, card_name, confidence) in enumerate(predictions):
            print(f"{i+1}. {card_name}")
            print(f"   Card ID: {card_id}")
            print(f"   Confidence: {confidence*100:.2f}%")

    # Batch inference mode
    elif args.image_dir and not args.evaluate:
        image_paths = []
        for ext in ['*.jpg', '*.png', '*.jpeg']:
            image_paths.extend(Path(args.image_dir).glob(ext))
        image_paths = sorted([str(p) for p in image_paths])
        print(f"\nClassifying {len(image_paths)} images from: {args.image_dir}")

        all_predictions = classifier.predict_batch(
            image_paths,
            k=args.top_k,
            batch_size=args.batch_size
        )

        for img_path, predictions in zip(image_paths, all_predictions):
            print(f"\n{Path(img_path).name}:")
            for i, (card_id, card_name, confidence) in enumerate(predictions[:3]):
                print(f"  {i+1}. {card_name} ({confidence*100:.1f}%)")

    # Evaluation mode
    elif args.evaluate and args.image_dir:
        results = evaluate_on_validation(
            classifier,
            args.image_dir,
            k=args.top_k
        )

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {args.output}")

    else:
        parser.print_help()
        print("\nError: Provide either --image or --image_dir")


if __name__ == "__main__":
    main()
