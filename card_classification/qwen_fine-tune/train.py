import os
import json
import torch
from dataclasses import dataclass
from typing import Dict, List
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from PIL import Image

# Training configuration
CONFIG = {
    'model_name': "Qwen/Qwen2.5-VL-7B-Instruct",
    'output_dir': "checkpoints/qwen2.5-vl-7b-yugioh",
    'train_json': "dataset/train.json",
    'val_json': "dataset/val.json",
    'num_epochs': 3,
    'batch_size': 1,
    'gradient_accumulation_steps': 8,
    'learning_rate': 2.0e-4,
    'max_seq_length': 2048,
    'use_4bit': True,
    'use_flash_attention': True,
}


# Custom data collator for vision-language models
@dataclass
class DataCollatorForVisionSeq2Seq:
    processor: AutoProcessor
    max_length: int = 2048

    def __call__(self, features: List[Dict]) -> Dict:
        batch_messages = []

        # Convert dataset format to model format
        for feature in features:
            image = Image.open(feature['image']).convert('RGB')
            conversations = feature['conversations']

            messages = []
            for conv in conversations:
                if conv['from'] == 'user':
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": conv['value'].replace('<image>\n', '')}
                        ]
                    })
                elif conv['from'] == 'assistant':
                    messages.append({
                        "role": "assistant",
                        "content": conv['value']
                    })

            batch_messages.append(messages)

        # Process all messages in batch
        texts = []
        images_list = []

        for messages in batch_messages:
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)

            image_inputs, _ = process_vision_info(messages)
            if image_inputs:
                images_list.extend(image_inputs)

        batch = self.processor(
            text=texts,
            images=images_list if images_list else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        # Setup labels for training
        labels = batch["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels

        return batch


def load_model_and_processor(config):
    print(f"Loading model...")

    # Setup 4-bit quantization to save memory
    bnb_config = None
    if config['use_4bit']:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

    # Load processor
    processor = AutoProcessor.from_pretrained(
        config['model_name'],
        min_pixels=7168,
        max_pixels=14336,
    )

    # Model loading args
    model_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
    }

    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config

    # Try to use flash attention if available
    if config['use_flash_attention']:
        try:
            import flash_attn
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("Flash Attention 2 enabled")
        except ImportError:
            pass

    model = AutoModelForImageTextToText.from_pretrained(
        config['model_name'],
        **model_kwargs
    )

    # Prepare model for quantized training
    if bnb_config:
        torch.cuda.empty_cache()
        model.gradient_checkpointing_enable()
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True
        )

    # Apply LoRA adapters
    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, processor


def load_datasets(config):
    print(f"Loading datasets...")

    # Load JSON files
    with open(config['train_json'], 'r', encoding='utf-8') as f:
        train_data = json.load(f)

    with open(config['val_json'], 'r', encoding='utf-8') as f:
        val_data = json.load(f)

    # Convert to HuggingFace datasets
    train_dataset = Dataset.from_list(train_data)
    eval_dataset = Dataset.from_list(val_data)

    print(f"Training: {len(train_dataset)} examples")
    print(f"Validation: {len(eval_dataset)} examples")

    return train_dataset, eval_dataset


def train(config):
    print("Starting fine-tuning...")

    # Load everything
    model, processor = load_model_and_processor(config)
    train_dataset, eval_dataset = load_datasets(config)

    data_collator = DataCollatorForVisionSeq2Seq(
        processor=processor,
        max_length=config['max_seq_length']
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config['output_dir'],
        num_train_epochs=config['num_epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'],
        warmup_steps=100,
        max_grad_norm=1.0,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=50,
        logging_dir="logs",
        report_to=["tensorboard"],
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Run training
    print("Training...")
    train_result = trainer.train()

    # Save everything
    print("Saving model...")
    trainer.save_model()
    trainer.save_state()

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    print(f"Done! Model saved to {config['output_dir']}")


if __name__ == "__main__":
    train(CONFIG)
