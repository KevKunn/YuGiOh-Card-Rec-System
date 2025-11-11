import os
import argparse
import json
import numpy as np
import torch
from transformers import (
    BeitForImageClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from data_preparation import prepare_datasets


# Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Standard accuracy
    top1_accuracy = (predictions == labels).sum() / len(labels)

    # Check if true label is in top 3 predictions
    top3_preds = np.argsort(logits, axis=-1)[:, -3:]
    top3_accuracy = sum([labels[i] in top3_preds[i] for i in range(len(labels))]) / len(labels)

    # Same for top 5
    top5_preds = np.argsort(logits, axis=-1)[:, -5:]
    top5_accuracy = sum([labels[i] in top5_preds[i] for i in range(len(labels))]) / len(labels)

    return {
        "accuracy": top1_accuracy,
        "top3_accuracy": top3_accuracy,
        "top5_accuracy": top5_accuracy,
    }


def train(
    image_dir: str,
    output_dir: str,
    model_name: str = "microsoft/beit-base-patch16-224-pt22k",
    image_size: int = 224,
    num_epochs: int = 5,
    batch_size: int = 16,
    gradient_accumulation_steps: int = 2,
    learning_rate: float = 5e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.1,
    fp16: bool = True,
    seed: int = 42,
    early_stopping_patience: int = 3,
    save_total_limit: int = 3,
    logging_steps: int = 100,
):
    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "config"), exist_ok=True)

    print(f"Training BEiT model: {model_name}")
    print(f"Output: {output_dir}")

    # Data Loading
    train_dataset, val_dataset, label2id, id2label = prepare_datasets(
        image_dir=image_dir,
        output_dir=os.path.join(output_dir, "config"),
        image_size=image_size,
        seed=seed
    )

    num_labels = len(label2id)
    print(f"Classes: {num_labels}")

    # Model Setup
    model = BeitForImageClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={int(k): v for k, v in id2label.items()},
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    # Training Configuration
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        label_smoothing_factor=label_smoothing,
        fp16=fp16 and torch.cuda.is_available(),
        bf16=False,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=logging_steps,
        logging_first_step=True,
        report_to=["tensorboard"],
        eval_strategy="epoch",
        eval_on_start=False,
        save_strategy="epoch",
        save_total_limit=save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        seed=seed,
    )

    # Set up trainer with early stopping
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)]
    )

    # Training
    print("\nStarting training...")
    train_result = trainer.train()

    print(f"\nTraining complete in {train_result.metrics['train_runtime']:.2f}s")

    # Save everything
    trainer.save_model(os.path.join(output_dir, "final_model"))
    trainer.save_state()

    with open(os.path.join(output_dir, "train_results.json"), 'w') as f:
        json.dump(train_result.metrics, f, indent=2)

    # Final Evaluation
    eval_results = trainer.evaluate()

    print(f"\nVal Accuracy: {eval_results['eval_accuracy']:.4f}")
    print(f"Val Top-3: {eval_results['eval_top3_accuracy']:.4f}")
    print(f"Val Top-5: {eval_results['eval_top5_accuracy']:.4f}")

    with open(os.path.join(output_dir, "eval_results.json"), 'w') as f:
        json.dump(eval_results, f, indent=2)

    return trainer, eval_results


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train BEiT on Yu-Gi-Oh! cards")

    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/beit-base-yugioh")
    parser.add_argument("--model_name", type=str, default="microsoft/beit-base-patch16-224-pt22k")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        image_size=args.image_size,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        fp16=not args.no_fp16,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
    )


if __name__ == "__main__":
    main()
