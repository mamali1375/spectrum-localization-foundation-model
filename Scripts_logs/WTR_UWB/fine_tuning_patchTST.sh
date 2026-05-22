#!/bin/bash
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

echo "Installing peft..."
if python3 -m pip install peft --quiet; then
    echo "peft installed successfully."
else
    echo "Failed to install peft."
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

echo "Installing loralib..."
if python3 -m pip install loralib --quiet; then
    echo "loralib installed successfully."
else
    echo "Failed to install loralib."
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
output_dir="/path/to/project/results/fine_tune_run_$timestamp"
mkdir -p "$output_dir"

echo "Running fine-tuning experiment..."

python -u main.py \
  --experiment fine_tune \
  --data_dir /path/to/project/data \
  --output_dir "$output_dir" \
  --model_type classification \
  --pretrained_weights /path/to/project/results/pretraining_run/best_model.pth \
  --context_length 4096 \
  --patch_length 128 \
  --stride 32 \
  --patch_stride 32 \
  --num_channels 2 \
  --num_classes 2 \
  --d_model 128 \
  --num_heads 4 \
  --num_layers 4 \
  --path_dropout  0.3 \
  --ff_dropout   0.3  \
  --attention_dropout 0.3 \
  --positional_dropout 0.3 \
  --head_dropout   0.3 \
  --task_name CellWiFi \
  --finetune_mode 'FN' \
  --batch_size 64 \
  --epochs 200 \
  --lr 1e-4 \
  --weight_decay 1e-2 \
  --patience 25 \
  --lr_patience 5 \
  --lr_factor 0.5

echo "Fine-tuning completed."
