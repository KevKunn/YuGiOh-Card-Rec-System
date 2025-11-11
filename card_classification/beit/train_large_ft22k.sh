#!/bin/bash

python train_beit.py \
    --image_dir ../card_images/reference_images_sorted \
    --output_dir checkpoints/beit-large-ft22k-yugioh \
    --model_name microsoft/beit-large-patch16-224-pt22k-ft22k \
    --num_epochs 30 \
    --batch_size 16 \
    --gradient_accumulation_steps 8 \
    --learning_rate 3e-5 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --label_smoothing 0.0 \
    --early_stopping_patience 5 \
    --logging_steps 50
