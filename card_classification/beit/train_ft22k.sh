#!/bin/bash

python train_beit.py \
    --image_dir ../card_images/reference_images_sorted \
    --output_dir checkpoints/beit-base-ft22k-yugioh \
    --model_name microsoft/beit-base-patch16-224-pt22k-ft22k \
    --num_epochs 30 \
    --batch_size 32 \
    --gradient_accumulation_steps 4 \
    --learning_rate 5e-5 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --label_smoothing 0.0 \
    --early_stopping_patience 5 \
    --logging_steps 50
