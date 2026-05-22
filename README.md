# Foundation Model for Wireless Signal Classification and UWB Ranging

This repository provides a foundation model framework based on **PatchTST** for wireless time-series signals. It supports self-supervised pretraining, supervised pretraining, and fine-tuning for multiple downstream tasks including wireless technology recognition, modulation classification, and UWB ranging error regression.

---

## Repository Structure

```
wtr_uwb_modulation_foundaiton/
├── main.py                          # Entry point: CLI argument parsing and experiment dispatch
├── data_loader/
│   ├── fine_tune_loader.py          # Classification fine-tuning data loaders (task/environment filtering)
│   ├── fine_tune_loader_regression.py  # Regression fine-tuning data loaders (UWB ranging)
│   ├── supervised_loader.py         # Supervised pretraining data loaders (pre-split HDF5 files)
│   └── unsupervised_loader.py       # Unsupervised pretraining data loaders (label/environment filtering)
├── experiments/
│   ├── pretraining.py               # Self-supervised masked pretraining
│   ├── pretraining_s3.py            # Pretraining with S3 time-series augmentation
│   ├── supervised_pretraining.py    # Supervised classification pretraining
│   ├── fine_tune.py                 # Fine-tuning with multiple PEFT strategies (multi-seed)
│   ├── fine_tune_sample.py          # Few-shot fine-tuning vs. number of samples per environment
│   ├── finetune_regression_sample.py  # Regression fine-tuning vs. training data percentage
│   └── class_distribution.py       # Class balance analysis at different data fractions
├── models/
│   ├── patchtst.py                  # PatchTST model builder (pretraining / classification / regression)
│   └── s3_module.py                 # S3 augmentation wrapper (nn.Module)
├── plotting_saving/
│   ├── utils.py                     # Saving configs, logs, plots, confusion matrices
│   ├── lora_utils.py                # LoRA linear layer and apply_lora helper
│   └── tsne_plot.py                 # t-SNE visualisation of encoder embeddings
└── Scripts_logs/WTR_UWB/
    ├── pretraining_patchTST.sh           # Pretraining launch script
    ├── pretraining_patchTST_s3.sh        # Pretraining with S3 launch script
    ├── supervised_pretraining_patchTST.sh  # Supervised pretraining launch script
    ├── fine_tuning_patchTST.sh           # Fine-tuning launch script
    ├── fine_tuning_patchTST_s3.sh        # Fine-tuning with S3 encoder launch script
    ├── fine_tuning_sample_patchTST.sh    # Few-shot fine-tuning launch script
    ├── fine_tuning_regression_sample.sh  # Regression fine-tuning launch script
    └── class_dist_print.sh               # Class distribution analysis launch script
```

---

## Overview

### Model

The backbone is **PatchTST** ([HuggingFace Transformers](https://huggingface.co/docs/transformers/model_doc/patchtst)), a patch-based Transformer for time-series data. Input signals are divided into patches and processed with a multi-head self-attention encoder.

An optional **S3 (Segment Shuffle and Scramble)** module can be prepended to the model during pretraining to apply segment-level augmentation before the PatchTST encoder.

### Tasks

| Task name | Description |
|---|---|
| `pretraining` | Self-supervised masked reconstruction pretraining |
| `supervised_pretraining` | Supervised classification pretraining on labelled data |
| `fine_tune` | Downstream classification fine-tuning with PEFT strategies |
| `fine_tune_sample` | Few-shot classification evaluation varying samples per environment |
| `regression_sample` | UWB ranging error regression fine-tuning |
| `class_dist_print` | Print class distribution at different data fraction levels |

### Downstream Classification Tasks

| `--task_name` | Classes |
|---|---|
| `SubGhz` | 802.11ah, Zigbee, LoRa, Sigfox |
| `CellWiFi` | LTE, WiFi, DVB-T, 5G |
| `TechRec` | All 8 technologies above |
| `UWB` | LOS, NLOS |
| `modulation` | 11 modulation classes (labels 10–20) |

### Fine-tuning Modes (`--finetune_mode`)

| Mode | Description |
|---|---|
| `full` | Full fine-tuning of all parameters |
| `LP` | Linear probing — encoder frozen, only head trained |
| `FN` | Full fine-tuning (alias) |
| `LP-FN` | Linear probing for N epochs, then full fine-tuning |
| `lora` | LoRA applied to attention and FFN layers |
| `ia3` | IA3 adapters on output projections and FFN |
| `LP-lora` | Linear probing then LoRA-based fine-tuning |
| `LP-ia3` | Linear probing then IA3-based fine-tuning |

---

## Data Format

The code expects HDF5 (`.h5`) files with the following datasets:

- `data` — signal samples, shape `(N, num_channels, sequence_length)`
- `labels` — integer class labels, shape `(N,)`
- `SNR` — (optional) signal-to-noise ratio, shape `(N,)` — used for modulation task
- `error` — (optional) UWB ranging error in metres, shape `(N,)` — used for regression
- `environment` — (optional) environment string label, shape `(N,)` — used for UWB filtering

For supervised pretraining, three separate files are expected in `--data_dir`:
- `combined_train_data.h5`
- `combined_valid_data.h5`
- `combined_test_data.h5`

For fine-tuning experiments, a single `combined_test_data.h5` file is used and split internally into train/val/test.

---

## Installation

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install transformers h5py scikit-learn loralib peft torchinfo s3-timeseries
```

---

## Usage

All experiments are launched via `main.py`.

### Self-supervised Pretraining

```bash
python main.py \
  --experiment pretraining \
  --data_dir /path/to/data \
  --output_dir /path/to/output \
  --model_type pretraining \
  --context_length 4096 \
  --patch_length 128 \
  --stride 32 \
  --patch_stride 32 \
  --num_channels 2 \
  --d_model 128 --num_heads 4 --num_layers 4 \
  --mask_ratio 0.25 --mask_type random \
  --batch_size 64 --epochs 250 --lr 1e-4
```

To enable S3 augmentation, add `--enable_S3 --num_S3_layers 3 --num_segments 8` and change `--experiment` to `pretraining` (S3 is auto-detected via `--enable_S3`).

### Supervised Pretraining

```bash
python main.py \
  --experiment supervised_pretraining \
  --data_dir /path/to/data \
  --output_dir /path/to/output \
  --model_type classification \
  --num_classes 10 \
  --context_length 4096 --patch_length 128 --stride 128 --patch_stride 128 \
  --num_channels 2 --d_model 128 --num_heads 4 --num_layers 4 \
  --batch_size 64 --epochs 200 --lr 1e-3
```

### Fine-tuning

```bash
python main.py \
  --experiment fine_tune \
  --data_dir /path/to/data \
  --output_dir /path/to/output \
  --model_type classification \
  --pretrained_weights /path/to/pretrained/best_model.pth \
  --task_name TechRec \
  --finetune_mode LP-FN \
  --linear_probe_epochs 10 \
  --context_length 4096 --patch_length 128 --stride 32 --patch_stride 32 \
  --num_channels 2 --d_model 128 --num_heads 4 --num_layers 4 \
  --batch_size 64 --epochs 200 --lr 1e-4 \
  --seeds 42 123 456 2025
```

### UWB Ranging Error Regression

```bash
python main.py \
  --experiment regression_sample \
  --data_dir /path/to/data \
  --output_dir /path/to/output \
  --model_type regression \
  --pretrained_weights /path/to/pretrained/best_model.pth \
  --task_name UWB \
  --finetune_mode full \
  --context_length 4096 --patch_length 128 --stride 32 --patch_stride 32 \
  --num_channels 2 --d_model 128 --num_heads 4 --num_layers 4 \
  --batch_size 64 --epochs 300 --lr 1e-4
```

### t-SNE Visualisation

```bash
cd plotting_saving
python tsne_plot.py /path/to/experiment/output_dir
```

---

## Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--experiment` | required | Experiment type |
| `--data_dir` | required | Path to HDF5 data directory |
| `--output_dir` | required | Path for saving results |
| `--model_type` | `patchtst` | `pretraining` / `classification` / `regression` |
| `--pretrained_weights` | `None` | Path to pretrained encoder checkpoint |
| `--context_length` | 4096 | Input sequence length |
| `--patch_length` | 128 | Patch size |
| `--stride` / `--patch_stride` | 128 | Stride between patches |
| `--num_channels` | 2 | Number of input channels |
| `--d_model` | 128 | Transformer embedding dimension |
| `--num_heads` | 4 | Number of attention heads |
| `--num_layers` | 4 | Number of encoder layers |
| `--mask_ratio` | 0.5 | Masking ratio for pretraining |
| `--task_name` | `TechRec` | Downstream task name |
| `--finetune_mode` | `full` | PEFT strategy for fine-tuning |
| `--lora_r` | 8 | LoRA rank |
| `--lora_alpha` | 1.0 | LoRA scaling factor |
| `--seeds` | `42 123 456 2025` | Random seeds for repeated runs |
| `--enable_S3` | flag | Enable S3 augmentation during pretraining |

---

## Outputs

Each experiment saves to `--output_dir`:

- `Args.json` — full argument configuration
- `best_model.pth` — best model checkpoint (by validation loss)
- `training_log.csv` — per-epoch train and validation losses
- `training_plot.pdf` — loss curve plot
- `confusion_matrix.pdf` — test set confusion matrix (classification)
- `mean_confusion_matrix.pdf` — averaged confusion matrix over seeds (fine-tuning)
- `accuracy_vs_samples_per_env.csv/.pdf` — few-shot accuracy curve (fine-tune sample)

---

## Dependencies

- Python ≥ 3.8
- PyTorch ≥ 1.13
- HuggingFace Transformers
- h5py
- scikit-learn
- loralib
- peft
- s3-timeseries
- matplotlib, pandas, numpy

---

## Citation

If you use this code, please cite the following paper:

```bibtex
@article{cheraghinia2025foundation,
  author  = {M. Cheraghinia and E. De Poorter and J. Fontaine and M. Debbah and A. Shahid},
  title   = {A Foundation Model for Wireless Technology Recognition and Localization Tasks},
  journal = {IEEE Open Journal of the Communications Society},
  volume  = {6},
  pages   = {9879--9896},
  year    = {2025},
  doi     = {10.1109/OJCOMS.2025.3636436}
}
```

> M. Cheraghinia, E. De Poorter, J. Fontaine, M. Debbah and A. Shahid, "A Foundation Model for Wireless Technology Recognition and Localization Tasks," in IEEE Open Journal of the Communications Society, vol. 6, pp. 9879–9896, 2025, doi: 10.1109/OJCOMS.2025.3636436.

### Related Works

- **S3 (Segment Shuffle and Scramble):** [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0898f05f6c1d247be3eab8da93d33da1-Abstract-Conference.html)
- **PatchTST:** [ICLR 2023](https://openreview.net/forum?id=Jbdc0vTOcol&trk=public_post_comment-text)
