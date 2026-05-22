# experiments/fine_tune_sample.py
# Few-shot fine-tuning experiment: evaluates classification accuracy as a function
# of the number of labelled samples per environment class.
import os
import torch
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import nn

from models.patchtst import build_patchtst_model
from data_loader.fine_tune_loader import get_fine_tune_loaders, get_filtered_environment_dataloaders
from plotting_saving.utils import (
    save_model_config, save_training_log, save_training_plot, save_confusion_matrix, plot_accuracy_vs_data_percentage
)

def freeze_encoder_layers(model, keep_last=0):
    layers = model.model.encoder.layers
    for i, layer in enumerate(layers[:-keep_last]):
        for param in layer.parameters():
            param.requires_grad = False

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        outputs = model(past_values=x)
        logits = outputs.prediction_logits
        loss = nn.CrossEntropyLoss()(logits, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def validate(model, dataloader, device):
    model.eval()
    preds, targets, total_loss = [], [], 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = model(past_values=x)
            logits = outputs.prediction_logits
            loss = nn.CrossEntropyLoss()(logits, y)
            total_loss += loss.item()
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            targets.extend(y.cpu().numpy())
    acc = accuracy_score(targets, preds)
    return total_loss / len(dataloader), acc, preds, targets

def run_fine_tune_sample(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #['iiot19', 'iiot20', 'office', 'hallway','hallway1st', 'lab'] 
    if args.task_name == "UWB":
        allowed_envs = ['iiot19', 'iiot20', 'office', 'hallway', 'hallway1st', 'lab']
        train_loader_full, val_loader, test_loader, num_classes_task, train_environments = get_filtered_environment_dataloaders(
            os.path.join(args.data_dir, 'combined_test_data.h5'),
            args.batch_size,
            allowed_environments=allowed_envs
        )
    else:
        train_loader_full, val_loader, test_loader, num_classes_task = get_fine_tune_loaders(
            os.path.join(args.data_dir, 'combined_test_data.h5'),
            args.task_name,
            args.batch_size)
    args.num_classes = num_classes_task
    full_train_dataset = train_loader_full.dataset
    full_train_indices = np.arange(len(full_train_dataset))


    n_samples_steps = [1, 4, 8] + list(range(10, 101, 10)) + list(range(120, 161, 20))
    test_accuracies = []

    os.makedirs(args.output_dir, exist_ok=True)
    save_model_config(args, os.path.join(args.output_dir, "Args.json"))


    
    for n_samples_per_env in n_samples_steps:
        print(f"\n=== Running for {n_samples_per_env} samples per environment ===")
        selected_indices = []

        for env_name in allowed_envs:
            env_indices = full_train_indices[train_environments == env_name]
            
            if len(env_indices) < n_samples_per_env:
                print(f"Warning: Only {len(env_indices)} samples available for '{env_name}'. Using all of them.")
                n_select = len(env_indices)
            else:
                n_select = n_samples_per_env
            
            if n_select > 0:
                selected_indices.extend(np.random.choice(env_indices, n_select, replace=False))

        train_subset = Subset(full_train_dataset, selected_indices)
        n_samples = len(train_subset)
        adaptive_batch_size = max(10, min(args.batch_size, n_samples // 10))
        print(f"Using batch size {adaptive_batch_size} for {n_samples} total samples.")
        train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)

        model = build_patchtst_model(args).to(device)
        freeze_encoder_layers(model)

        if args.finetune_mode == 'lora':
            from peft import get_peft_model, LoraConfig, TaskType
            peft_cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                inference_mode=False,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
            )
            model = get_peft_model(model, peft_cfg)

        if args.pretrained_weights:
            print("weight loading started ----")
            checkpoint = torch.load(args.pretrained_weights, map_location=device)
            encoder_state = {k.replace("model.encoder.", ""): v for k, v in checkpoint.items()
                             if k.startswith("model.encoder.")}
            model.model.encoder.load_state_dict(encoder_state, strict=True)

        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=args.lr_patience, factor=args.lr_factor)

        best_val_loss = float('inf')
        no_improve_counter = 0
        epoch_train_losses = []

        for epoch in range(args.epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_loss, val_acc, _, _ = validate(model, val_loader, device)
            epoch_train_losses.append(train_loss)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(args.output_dir, "tmp_best_model.pth"))
                no_improve_counter = 0
            else:
                no_improve_counter += 1
                if no_improve_counter >= args.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        plt.figure()
        plt.plot(epoch_train_losses, label="Training Loss")
        plt.title(f"Training Loss Curve ({n_samples_per_env} samples per env)")
        plt.xlabel("Epoch")
        plt.ylabel("CrossEntropy Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"loss_curve_{n_samples_per_env}_samples.pdf"))
        plt.close()

        model.load_state_dict(torch.load(os.path.join(args.output_dir, "tmp_best_model.pth")))
        _, test_acc, _, _ = validate(model, test_loader, device)
        test_accuracies.append(test_acc)
        print(f"[{n_samples_per_env} samples/env] Test Accuracy: {test_acc:.4f}")

    samples_per_env_vals = list(n_samples_steps)
    plot_path = os.path.join(args.output_dir, "accuracy_vs_samples_per_env.pdf")
    plot_accuracy_vs_data_percentage(samples_per_env_vals, test_accuracies, plot_path)

    pd.DataFrame({
        "SamplesPerEnvironment": samples_per_env_vals,
        "TestAccuracy": test_accuracies
    }).to_csv(os.path.join(args.output_dir, "accuracy_vs_samples_per_env.csv"), index=False)