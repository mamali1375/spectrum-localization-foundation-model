# experiments/fine_tune.py
# Full fine-tuning experiment for classification tasks.
# Supports multiple PEFT strategies: full fine-tuning, linear probing (LP),
# LP+FN, LoRA, IA3, LP-LoRA, and LP-IA3. Runs over multiple random seeds.
import os
import torch
import numpy as np
import json
import random
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import nn
import loralib as lora

from models.patchtst import build_patchtst_model
from data_loader.fine_tune_loader import get_fine_tune_loaders, get_filtered_environment_dataloaders
from plotting_saving.utils import (
    save_model_config, save_training_log, save_training_plot, save_confusion_matrix
)
from models.s3_module import S3Wrapper

def freeze_encoder_layers(model, keep_last=0):
    layers = model.model.encoder.layers
    total_layers = len(layers)
    freeze_count = total_layers - keep_last if keep_last < total_layers else 0

    for i in range(freeze_count):
        print(f"Freezing layer {i}")
        for param in layers[i].parameters():
            param.requires_grad = False

def unfreeze_positional_embeddings(model):
    for name, param in model.named_parameters():
        if "position_enc" in name:
            print(f"Unfreezing positional embedding: {name}")
            param.requires_grad = True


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
                            print(f"      Parameter: {param_name}, Requires Gradient: {param.requires_grad}")
                else:
                    for param_name, param in submodule.named_parameters():
                        print(f"    Parameter: {param_name}, Requires Gradient: {param.requires_grad}")
        else:
            for param_name, param in module.named_parameters():
                print(f"  Parameter: {param_name}, Requires Gradient: {param.requires_grad}")

def check_positional_embedding_status(model):
    for name, param in model.named_parameters():
        if 'pos' in name.lower() or 'position' in name.lower():
            print(f"Parameter: {name}, Requires Grad: {param.requires_grad}")


def train_one_epoch(model, dataloader, optimizer, device, s3_module=None):
    model.train()
    total_loss = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        if s3_module:
            x = s3_module(x)
        outputs = model(past_values=x)
        logits = outputs.prediction_logits
        loss = nn.CrossEntropyLoss()(logits, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def validate(model, dataloader, device, s3_module=None):
    model.eval()
    preds, targets, total_loss = [], [], 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            if s3_module:
                x = s3_module(x)
            outputs = model(past_values=x)
            logits = outputs.prediction_logits
            loss = nn.CrossEntropyLoss()(logits, y)
            total_loss += loss.item()
            preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            targets.extend(y.cpu().numpy())
    acc = accuracy_score(targets, preds)
    return total_loss / len(dataloader), acc, preds, targets


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16, dropout_p=0.0, bias=True):
        super().__init__()
        self.orig_module = nn.Linear(in_features, out_features, bias=bias)
        
        # Freeze original weights
        for param in self.orig_module.parameters():
            param.requires_grad = False
            
        # LoRA components
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        self.dropout = nn.Dropout(dropout_p)
        self.alpha = alpha
        self.r = r
        self.scaling = alpha / r
        
        # Initialize LoRA weights
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
    def forward(self, x):
        orig_output = self.orig_module(x)
        lora_output = self.lora_B(self.dropout(self.lora_A(x))) * self.scaling
        return orig_output + lora_output
    
    def get_delta_weights(self):
        # For saving just the delta weights if needed
        return self.lora_B.weight @ self.lora_A.weight * self.scaling


def apply_lora_recursive(model, lora_r=8, lora_alpha=16, lora_dropout=0.1, target_modules=None):
    """
    Recursively apply LoRA to all linear layers in the model or only to specified target modules.
    
    Args:
        model: The model to modify
        lora_r: Rank of the LoRA decomposition
        lora_alpha: Alpha parameter for LoRA scaling
        lora_dropout: Dropout probability for LoRA layers
        target_modules: Optional list of module names to target (if None, applies to all nn.Linear)
    
    Returns:
        model: The modified model
        lora_layers: List of all created LoRA layers
    """
    lora_layers = []
    
    def _apply_lora(module, path=""):
        for name, child in list(module.named_children()):
            current_path = f"{path}.{name}" if path else name
            
            # If child is a linear layer and (no target_modules specified or it's in target_modules)
            if isinstance(child, nn.Linear) and (target_modules is None or 
                                                any(target in current_path for target in target_modules)):
                # Create LoRA layer
                wrapped = lora.Linear(
                    child.in_features,
                    child.out_features,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    merge_weights=False
                )
                # Copy original weights
                wrapped.weight.data.copy_(child.weight.data)
                if child.bias is not None and hasattr(wrapped, 'bias') and wrapped.bias is not None:
                    wrapped.bias.data.copy_(child.bias.data)
                
                # Replace the child
                setattr(module, name, wrapped)
                lora_layers.append(wrapped)
                print(f"Applied LoRA to: {current_path}")
            else:
                # Recurse on children
                _apply_lora(child, current_path)
    
    # Start recursive application
    _apply_lora(model)
    print(f"Total LoRA layers applied: {len(lora_layers)}")
    
    return model, lora_layers



# Apply LoRA to PatchTST model
def apply_lora_to_patchtst(model, rank=8, alpha=16, dropout=0.1, target_modules=None):
    if target_modules is None:
        # Default: Apply to attention layers and position-wise FFN in encoder
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    
    lora_layers = []
    
    def find_and_replace_linear(module, name):
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            
            # If this is a Linear layer and its name contains any target module name
            if isinstance(child, nn.Linear) and any(target in full_name for target in target_modules):
                # Create LoRA layer using loralib
                lora_layer = lora.Linear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=dropout,
                    bias=child.bias is not None,
                    merge_weights=False
                )
                
                # Copy the original weights to our new layer
                lora_layer.weight.data.copy_(child.weight.data)
                if child.bias is not None and hasattr(lora_layer, 'bias') and lora_layer.bias is not None:
                    lora_layer.bias.data.copy_(child.bias.data)
                
                # Replace the original layer with our LoRA layer
                if '.' in child_name:
                    parent_name, child_attr = child_name.rsplit('.', 1)
                    parent = getattr(module, parent_name)
                    setattr(parent, child_attr, lora_layer)
                else:
                    setattr(module, child_name, lora_layer)
                    
                print(f"Applied LoRA to: {full_name}")
                lora_layers.append(lora_layer)
            else:
                find_and_replace_linear(child, full_name)
    
    # Start the recursive process
    find_and_replace_linear(model, "")
    
    # For debugging and info
    print(f"Total LoRA layers applied: {len(lora_layers)}")
    
    # Return updated model and list of lora layers
    return model, lora_layers


# IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations) implementation
class IA3Linear(nn.Module):
    def __init__(self, linear_layer):
        super().__init__()
        self.orig_module = linear_layer
        
        # Freeze original weights
        for param in self.orig_module.parameters():
            param.requires_grad = False
            
        # IA3 component: learnable vector of scaling factors
        self.ia3_weights = nn.Parameter(torch.ones(linear_layer.out_features))
        
    def forward(self, x):
        orig_output = self.orig_module(x)
        # Element-wise multiplication along feature dimension
        return orig_output * self.ia3_weights
    
    def get_delta_weights(self):
        # For saving just the delta if needed
        return self.ia3_weights

# Apply IA3 to PatchTST model
def apply_ia3_to_patchtst(model, target_modules=None):
    if target_modules is None:
        # Default: Apply to output projection of attention and final FFN
        target_modules = ["out_proj", "fc2"]
    
    ia3_layers = []
    
    def find_and_replace_linear(module, name):
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            
            # If this is a Linear layer and its name contains any target module name
            if isinstance(child, nn.Linear) and any(target in full_name for target in target_modules):
                ia3_layer = IA3Linear(child)
                
                # Replace the original layer with our IA3 layer
                if '.' in child_name:
                    parent_name, child_attr = child_name.rsplit('.', 1)
                    parent = getattr(module, parent_name)
                    setattr(parent, child_attr, ia3_layer)
                else:
                    setattr(module, child_name, ia3_layer)
                    
                print(f"Applied IA3 to: {full_name}")
                ia3_layers.append(ia3_layer)
            else:
                find_and_replace_linear(child, full_name)
    
    # Start the recursive process
    find_and_replace_linear(model, "")
    
    # For debugging and info
    print(f"Total IA3 adapters applied: {len(ia3_layers)}")
    
    # Return updated model and list of ia3 layers
    return model, ia3_layers

def print_trainable_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable} / {total} ({100 * trainable / total:.2f}%)")

    
def run_fine_tune(args):
    mean_accs = []
    confusion_matrices = []

    for seed in args.seeds:
        print(f"\n[INFO] Running fine-tuning with seed: {seed}")

        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # Setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.task_name == 'modulation':
            train_loader, val_loader, test_loader, num_classes_task, snrs_test  = get_fine_tune_loaders(
                os.path.join(args.data_dir, 'combined_test_data.h5'), args.task_name, args.batch_size)
        if args.task_name == "UWB":
            train_loader, val_loader, test_loader, num_classes_task = get_filtered_environment_dataloaders(
                os.path.join(args.data_dir, 'combined_test_data.h5'), args.batch_size, allowed_environments = ['iiot19', 'iiot20']
            )
        else:
            train_loader, val_loader, test_loader, num_classes_task = get_fine_tune_loaders(
                os.path.join(args.data_dir, 'combined_test_data.h5'), args.task_name, args.batch_size)

            
        args.num_classes = num_classes_task

        s3_module = None
        if args.enable_S3:
            print("[INFO] S3 is enabled. Initializing S3 module...")
            s3_module = S3Wrapper(
                num_channels=args.num_channels,
                num_layers=args.num_S3_layers,
                num_segments=args.num_segments,
                segment_multiplier=args.segment_multiplier,
                shuffle_vector_dim=args.shuffle_vector_dim,
                use_conv_w_avg=bool(args.use_conv_w_avg)
            ).to(device)
        else:
            print("[INFO] S3 not enabled.")

        model = build_patchtst_model(args)
        model.to(device)

        if args.pretrained_weights:
            print(f"Loading encoder weights from {args.pretrained_weights}")
            checkpoint = torch.load(args.pretrained_weights, map_location=device)
            encoder_state = {k.replace("model.encoder.", ""): v for k, v in checkpoint.items()
                             if k.startswith("model.encoder.")}
            model.model.encoder.load_state_dict(encoder_state, strict=True)

        dummy_input = next(iter(train_loader))[0][:1].to(device)
        with torch.no_grad():
            encoder_output = model.model(past_values=dummy_input).last_hidden_state

        flattened_dim = encoder_output.numel() // encoder_output.size(0)

        model.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(0.3),
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, args.num_classes)
        )
        model.to(device)

        if args.finetune_mode == 'LP':
            print("Running in LINEAR PROBING mode...")
            freeze_encoder_layers(model, keep_last=0)
        
        elif args.finetune_mode == 'FN':
            print("Running in FULL FINE-TUNING mode...")
        
        elif args.finetune_mode == 'LP-FN':
            print(f"Running in LINEAR PROBING + FINE-TUNING mode... First {args.linear_probe_epochs} epochs will freeze encoder.")
            freeze_encoder_layers(model, keep_last=0)
        
        elif args.finetune_mode == 'lora':
            print("Running in LoRA mode...")
            model, lora_layers = apply_lora_to_patchtst(model,
                rank=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
            for name, param in model.named_parameters():
                if '.lora_' not in name and 'head' not in name:
                    param.requires_grad = False
            model.to(device)
            
        elif args.finetune_mode == 'ia3':
            print("Running in IA3 mode...")
            model, ia3_layers = apply_ia3_to_patchtst(model)
            for name, param in model.named_parameters():
                if 'ia3_weights' not in name and 'head' not in name:
                    param.requires_grad = False
            model.to(device)
            
        elif args.finetune_mode == 'LP-lora':
            print(f"Running in LINEAR PROBING + LoRA mode for {args.linear_probe_epochs} epochs...")
            model, lora_layers = apply_lora_to_patchtst(model,
                rank=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
            freeze_encoder_layers(model, keep_last=0)
            model.to(device)
        
        elif args.finetune_mode == 'LP-ia3':
            print(f"Running in LINEAR PROBING + IA3 mode for {args.linear_probe_epochs} epochs...")
            model, ia3_layers = apply_ia3_to_patchtst(model)
            freeze_encoder_layers(model, keep_last=0)
            model.to(device)
        
        else:
            raise ValueError(f"Unknown mode: {args.finetune_mode}")
                    
        unfreeze_positional_embeddings(model)
        check_frozen_modules(model)
        check_positional_embedding_status(model)
        #print(model)
        print_trainable_params(model)


        seed_output_dir = os.path.join(args.output_dir, f"seed_{seed}")
        os.makedirs(seed_output_dir, exist_ok=True)
        save_model_config(model.config, os.path.join(seed_output_dir, "model_config.json"))
        save_model_config(args, os.path.join(seed_output_dir, "Args.json"))

        #if args.finetune_mode in ['LP', 'LP-FN', 'LP-lora', 'LP-ia3']:
        #    current_lr = 1e-3  # Higher LR for linear probing or LoRA init
        #elif args.finetune_mode in ['FN']:
        #    current_lr = 1e-5  # Lower LR for full fine-tuning
        #elif args.finetune_mode in ['lora', 'ia3']:
        #    current_lr = 1e-4  # Moderate LR for LoRA/IA3
        #else:
        #    current_lr = args.lr  # Default
        
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr , weight_decay=args.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=args.lr_patience, factor=args.lr_factor)


        train_losses, val_losses, val_accuracies = [], [], []
        best_val_loss = float('inf')
        best_model_path = os.path.join(seed_output_dir, "best_model.pth")
        no_improve_counter = 0

        for epoch in range(args.epochs):
            if args.finetune_mode in ['LP-FN', 'LP-lora', 'LP-ia3'] and epoch == args.linear_probe_epochs:
                print(f"Unfreezing all encoder layers at epoch {epoch}")
            
                for name, param in model.model.encoder.named_parameters():
                    if args.finetune_mode == 'LP-lora' and '.lora_' in name:
                        param.requires_grad = True
                    elif args.finetune_mode == 'LP-ia3' and 'ia3_weights' in name:
                        param.requires_grad = True
                    elif args.finetune_mode == 'LP-FN':
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
            
                # ⬇️ Reset optimizer with a new learning rate
                #if args.finetune_mode == 'LP-FN':
                #    new_lr = 1e-5  # Lower LR for full fine-tuning
                #else:
                #    new_lr = 1e-4  # Moderate LR for LoRA/IA3
            
                optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
                scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=args.lr_patience, factor=args.lr_factor)
            
                check_frozen_modules(model)

            train_loss = train_one_epoch(model, train_loader, optimizer, device, s3_module)
            val_loss, val_acc, _, _ = validate(model, val_loader, device, s3_module)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)

            print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_path)
                no_improve_counter = 0
            else:
                no_improve_counter += 1
                if no_improve_counter >= args.patience:
                    print(f"Early stopping triggered after {epoch+1} epochs.")
                    break

        model.load_state_dict(torch.load(best_model_path))
        _, _, preds, targets = validate(model, test_loader, device, s3_module)

        if args.task_name == 'modulation':
            print("[INFO] Task is modulation — evaluating per SNR level...")
        
            # Reload test data and snrs (using loader.dataset.data/labels)
            test_data = test_loader.dataset.data
            test_labels = test_loader.dataset.labels
            test_snrs = snrs_test  
        
            unique_snrs = np.unique(test_snrs)
            for snr in unique_snrs:
                snr_indices = np.where(test_snrs == snr)[0]
                snr_subset = Subset(test_loader.dataset, snr_indices)
                snr_loader = DataLoader(snr_subset, batch_size=args.batch_size, shuffle=False)
        
                _, _, preds_snr, targets_snr = validate(model, snr_loader, device, s3_module)
                cm_snr = confusion_matrix(targets_snr, preds_snr)
                
                # Save confusion matrix per SNR
                filename = f"confusion_matrix_SNR_{int(snr)}.pdf"
                save_confusion_matrix(cm_snr, args.num_classes, os.path.join(seed_output_dir, filename))
                print(f"[INFO] Saved confusion matrix for SNR={snr}")
                
        acc = accuracy_score(targets, preds)
        cm = confusion_matrix(targets, preds)

        confusion_matrices.append(cm)
        mean_accs.append(acc)

        save_confusion_matrix(cm, args.num_classes, os.path.join(seed_output_dir, "confusion_matrix.pdf"))
        save_training_log(train_losses, val_losses, os.path.join(seed_output_dir, "training_log.csv"))
        save_training_plot(train_losses, val_losses, os.path.join(seed_output_dir, "training_plot.pdf"))

    avg_acc = np.mean(mean_accs)
    std_acc = np.std(mean_accs)
    print("\n===== Averaged Results =====")
    print(f"Mean Accuracy: {avg_acc:.4f} ± {std_acc:.4f}")

    mean_cm = np.mean(np.array(confusion_matrices), axis=0)
    mean_cm = np.round(mean_cm).astype(int)
    save_confusion_matrix(mean_cm, args.num_classes, os.path.join(args.output_dir, "mean_confusion_matrix.pdf"))
