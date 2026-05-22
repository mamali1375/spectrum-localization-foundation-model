#!/bin/bash

# Exit immediately on error
set -e

# Navigate to the project root directory
cd /path/to/project || {
    echo "Failed to navigate to the project directory"
    exit 1
}


echo "Updating pip and installing hdf5storage..."
python3 -m pip install --upgrade pip --quiet

echo "Installing h5py..."
if python3 -m pip install h5py --quiet; then
    echo "h5py installed successfully."
else
    echo "Failed to install h5py."
    exit 1
fi

echo "Installing transformers..."
if python3 -m pip install transformers --quiet; then
    echo "Transformers installed successfully."
else
    echo "Failed to install transformers."
    exit 1
fi
echo "Installing loralib..."
if python3 -m pip install loralib --quiet; then
    echo "loralib installed successfully."
else
    echo "Failed to install loralib."
    exit 1
fi
echo "Installing pytorch..."
if python3 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117 --quiet; then
    echo "pytorch installed successfully."
else
    echo "Failed to install pytorch."
    exit 1
fi

echo "Installing torchinfo..."
if python3 -m pip install torchinfo --quiet; then
    echo "torchinfo installed successfully."
else
    echo "Failed to install torchinfo."
    exit 1
fi


if pip install s3-timeseries --quiet; then
    echo "S3 installed successfully."
else
    echo "Failed to install S3."
    exit 1
fi


# Timestamped output directory
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir="/path/to/project/results/pretraining_run_$timestamp"
mkdir -p "$output_dir"

echo "Running training script..."
if python -u main.py \
    --experiment pretraining \
    --data_dir /path/to/project/data \
    --output_dir "$output_dir" \
    --model_type pretraining  \
    --context_length 4096 \
    --patch_length 128 \
    --stride 32 \
    --patch_stride 32 \
    --num_channels 2 \
    --num_classes 1 \
    --d_model 128 \
    --num_heads 4 \
    --num_layers 4 \
    --attention_dropout 0.3 \
    --positional_dropout 0.3 \
    --mask_ratio 0.25 \
    --mask_type random \
    --batch_size 64 \
    --epochs 250 \
    --lr 1e-4 \
    --weight_decay 1e-2 \
    --patience 35 \
    --lr_patience 5 \
    --filter_data \
    --lr_factor 0.5 ; then
    echo "Training completed successfully."
else
    echo "Training failed to complete."
    exit 1
fi

echo "All scripts have finished running."
