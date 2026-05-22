# experiments/class_distribution.py
# Prints per-class sample counts at various dataset percentage levels.
# Useful for analysing class balance across different data fractions.
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from data_loader.fine_tune_loader import get_fine_tune_loaders


def print_class_distribution(args):
    # Load full dataset
    train_loader_full, _, _, _ = get_fine_tune_loaders(
        os.path.join(args.data_dir, 'combined_test_data.h5'),
        args.task_name,
        args.batch_size)

    full_dataset = train_loader_full.dataset
    all_indices = np.arange(len(full_dataset))
    labels = np.array([full_dataset[i][1] for i in all_indices])
    unique_classes = np.unique(labels)

    # Define percentage steps
    first_range = np.linspace(0.01, 0.10, 10)
    second_range = np.linspace(0.10, 1.00, 10)
    percentages = np.concatenate([first_range, second_range])

    # Print class distribution for each percentage
    for pct in percentages:
        print(f"\n--- {int(pct * 100)}% of data ---")
        for cls in unique_classes:
            cls_indices = np.where(labels == cls)[0]
            n_select = max(1, int(len(cls_indices) * pct))
            print(f"Class {cls}: {n_select} samples")


