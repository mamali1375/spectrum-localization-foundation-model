# experiments/finetune_regression_sample.py
# Fine-tuning experiment for UWB ranging error regression.
# Evaluates MAE as a function of training data percentage across environments.
import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import nn
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt

from models.patchtst import build_patchtst_model
from data_loader.fine_tune_loader_regression import get_fine_tune_loaders_regression, get_filtered_environment_dataloaders
from plotting_saving.utils import save_model_config, plot_mae_vs_data_percentage, plot_accuracy_vs_data_percentage
from collections import defaultdict

def freeze_encoder_layers(model, keep_last=0):
    layers = model.model.encoder.layers
    total_layers = len(layers)
    freeze_count = total_layers - keep_last if keep_last < total_layers else 0
    for i in range(freeze_count):
        for param in layers[i].parameters():
            param.requires_grad = False

def check_frozen_modules(model):
    for name, module in model.named_children():
        print(f"Module: {name}")
        if name == 'model':
            for sub_name, submodule in module.named_children():
                print(f"  Sub-module: {sub_name}")
                if sub_name == 'encoder':
                    for layer_index, layer in enumerate(submodule.layers):
                        print(f"    Encoder Layer {layer_index}")
                        for param_name, param in layer.named_parameters():
                            print(f"      Parameter: {param_name}, Requires Gradient: {param.requires_grad_}")
                else:
                    for param_name, param in submodule.named_parameters():
                        print(f"    Parameter: {param_name}, Requires Gradient: {param.requires_grad_}")
        else:
            for param_name, param in module.named_children():
                print(f"  Parameter: {param_name}, Requires Gradient: {param.requires_grad_}")

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for x, y, e  in dataloader:
        x, y = x.to(device), y.to(device)
        outputs = model(past_values=x)
        preds = outputs.regression_outputs.view(-1)
        y = y.view(-1)
        loss = nn.MSELoss()(preds, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def validate(model, dataloader, device):
    model.eval()
    preds, targets, envs = [], [], []
    with torch.no_grad():
        for x, y, e in dataloader:
            x, y, e = x.to(device), y.to(device), e.cpu().numpy()
            outputs = model(past_values=x)
            preds_batch = outputs.regression_outputs.view(-1).cpu().numpy()
            y_batch = y.view(-1).cpu().numpy()
            preds.extend(preds_batch)
            targets.extend(y_batch)
            envs.extend(e)

    preds = np.array(preds)
    targets = np.array(targets)
    envs = np.array(envs)
    mse = mean_squared_error(targets, preds)
    mae = mean_absolute_error(targets, preds)
    r2 = r2_score(targets, preds)
    loc_mae_after = np.mean(np.abs(targets - preds))

    env_mae_after = {}
    env_mae_before = {}
    unique_envs_in_batch = np.unique(envs)
    env_map_rev = {v: k for k, v in {'iiot19': 0, 'iiot20': 1, 'office': 2, 'hallway': 3, 'hallway1st': 4, 'lab': 5, 'nan': -1}.items()}
    for env_idx in unique_envs_in_batch:
        mask = (envs == env_idx)
        if np.any(mask):
            env_name = env_map_rev.get(env_idx, f"Unknown_{env_idx}")
            env_mae_after[env_name] = np.mean(np.abs(targets[mask] - preds[mask]))
            env_mae_before[env_name] = np.mean(np.abs(targets[mask]))  # MAE of the raw errors

    return mse, mae, r2, loc_mae_after, preds, targets, env_mae_after, env_mae_before

def run_fine_tune_regression(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader_full, val_loader, test_loader = get_filtered_environment_dataloaders(
        os.path.join(args.data_dir, 'combined_test_data.h5'), args.batch_size, allowed_environments = ['lab']
    )
    full_train_dataset = train_loader_full.dataset
    full_indices = np.arange(len(full_train_dataset))
    full_envs_raw = full_train_dataset.environments
    full_envs = [env.decode('utf-8') if isinstance(env, bytes) else env for env in full_envs_raw]
    unique_envs_all = np.unique(full_envs)

    env_to_indices = defaultdict(list)
    for idx, env in enumerate(full_envs):
        env_to_indices[env].append(idx)

    #percentages = np.concatenate([np.linspace(0.01, 0.10, 10), np.linspace(0.10, 1.0, 10)])
    percentages = [1.0]
    r2_scores, mae_scores = [], []
    loc_mae_before_list, loc_mae_after_list = [], []
    env_mae_after_all_pct = defaultdict(list)
    env_mae_before_all_pct = defaultdict(list)
    train_env_mae_before_all_pct = defaultdict(list) # New dictionary for train set MAE before

    output_env_dir = os.path.join(args.output_dir, "environment_data")
    os.makedirs(output_env_dir, exist_ok=True)
    output_plot_dir = os.path.join(args.output_dir, "environment_mae_plots")
    os.makedirs(output_plot_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    save_model_config(args, os.path.join(args.output_dir, "Args.json"))

    for pct_idx, pct in enumerate(percentages):
        pct_label = int(pct * 100)
        print(f"\n=== Running for {pct_label}% of data ===")

        selected_indices = []
        for env in unique_envs_all:
            indices_in_env = env_to_indices[env]
            n_samples_env = max(1, int(len(indices_in_env) * pct))
            selected_indices.extend(np.random.choice(indices_in_env, min(n_samples_env, len(indices_in_env)), replace=False))

        train_subset = Subset(full_train_dataset, selected_indices)
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)

        train_envs_subset_raw = [full_train_dataset.environments[i] for i in selected_indices]
        train_envs_subset = [env.decode('utf-8') if isinstance(env, bytes) else env for env in train_envs_subset_raw]
        train_targets_subset = np.array([full_train_dataset[i][1] for i in selected_indices])

        env_to_targets_train = defaultdict(list)
        for env, target in zip(train_envs_subset, train_targets_subset):
            env_to_targets_train[env].append(target)

        env_mae_before_train_subset = {}
        for env, targets in env_to_targets_train.items():
            env_mae_before_train_subset[env] = np.mean(np.abs(targets)) if targets else 0

        loc_mae_before_train = np.mean(np.abs(train_targets_subset))
        print(f"[{pct_label}%] MAE before correction (avg |x| on train): {loc_mae_before_train:.2f}")

        model = build_patchtst_model(args).to(device)
        dummy_input = next(iter(train_loader))[0][:1].to(device)
        with torch.no_grad():
            encoder_output = model.model(past_values=dummy_input).last_hidden_state
        flattened_dim = encoder_output.numel() // encoder_output.size(0)
        print(f"Encoder output shape: {encoder_output.shape}")
        print(f"Flattened dimension: {flattened_dim}")

        model.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(0.3),
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, args.num_classes)
        )
        model.to(device)
        freeze_encoder_layers(model)
        check_frozen_modules(model)
        if args.finetune_mode == 'lora':
            from peft import get_peft_model, LoraConfig, TaskType
            peft_cfg = LoraConfig(
                task_type=TaskType.REGRESSION,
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

        best_val_loss, no_improve_counter = float('inf'), 0
        epoch_train_losses = []
        for epoch in range(args.epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_mse, _, _, _, _, _, _, _ = validate(model, val_loader, device)
            epoch_train_losses.append(train_loss)
            scheduler.step(val_mse)
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                torch.save(model.state_dict(), os.path.join(args.output_dir, "tmp_best_model.pth"))
                no_improve_counter = 0
            else:
                no_improve_counter += 1
                if no_improve_counter >= args.patience:
                    break
        plt.figure()
        plt.plot(epoch_train_losses, label="Training Loss")
        plt.title(f"Training Loss Curve ({pct_label}%)")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f"loss_curve_{pct_label}pct.pdf"))
        plt.close()

        model.load_state_dict(torch.load(os.path.join(args.output_dir, "tmp_best_model.pth")))
        test_mse, test_mae, test_r2, loc_mae_after, _, _, env_mae_after, env_mae_before_test = validate(model, test_loader, device)

        print(f"[{pct_label}%] MAE after correction (avg |x - y|): {loc_mae_after:.2f}")
        r2_scores.append(test_r2)
        mae_scores.append(test_mae)
        loc_mae_before_list.append(loc_mae_before_train)
        loc_mae_after_list.append(loc_mae_after)

        for env, mae in env_mae_after.items():
            env_mae_after_all_pct[env].append(mae)
        for env, mae in env_mae_before_test.items():
            env_mae_before_all_pct[env].append(mae)
        for env, mae in env_mae_before_train_subset.items():
            train_env_mae_before_all_pct[env].append(mae)

        print("MAE before:", loc_mae_before_train)
        print("MAE after:", loc_mae_after)

    percent_vals = [int(p * 100) for p in percentages]
    plot_accuracy_vs_data_percentage(percent_vals, r2_scores, os.path.join(args.output_dir, "r2_vs_data_percentage.pdf"))
    plot_mae_vs_data_percentage(percent_vals, mae_scores, os.path.join(args.output_dir, "mae_vs_data_percentage.pdf"))

    # Overall localization MAE comparison plot
    plt.figure()
    plt.plot(percent_vals, loc_mae_before_list, label="Before Correction", marker='o')
    plt.plot(percent_vals, loc_mae_after_list, label="After Correction", marker='o')
    plt.xlabel("Data Percentage")
    plt.ylabel("Localization MAE (m)")
    plt.title("Overall Localization Error Before vs After Correction")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "localization_mae_comparison.pdf"))
    plt.close()

    # Environment-specific localization MAE comparison plots
    num_train_samples_per_pct = [max(1, int(len(full_indices) * p)) for p in percentages]
    for env, mae_after_list in env_mae_after_all_pct.items():
        mae_before_list_train = train_env_mae_before_all_pct.get(env, [])
        mae_before_list_test = env_mae_before_all_pct.get(env, [])

        plt.figure()
        plt.plot(num_train_samples_per_pct, mae_after_list, label='After Correction', marker='o')
        if mae_before_list_train:
            plt.plot(num_train_samples_per_pct, mae_before_list_train, label='Before Correction (Train)', marker='x')
        plt.xlabel("Number of Training Samples")
        plt.ylabel("Localization MAE (m)")
        plt.title(f"Localization MAE vs. Training Samples ({env})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_plot_dir, f"loc_mae_vs_samples_{env}.pdf"))
        plt.close()

    # Save CSV
    data = {
        "Percentage": [int(p * 100) for p in percentages],
        "TestR2Score": r2_scores,
        "TestMAE": mae_scores,
        "LocMAE_Before": loc_mae_before_list,
        "LocMAE_After": loc_mae_after_list,
    }
    for env in unique_envs_all:
        data[f"Env_{env}_MAE_Before"] = train_env_mae_before_all_pct.get(env, [])
        data[f"Env_{env}_MAE_After"] = env_mae_after_all_pct.get(env, [])
    pd.DataFrame(data).to_csv(os.path.join(args.output_dir, "regression_results_with_localization_mae.csv"), index=False)
