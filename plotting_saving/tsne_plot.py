# plotting_saving/tsne_plot.py
# Generates t-SNE visualisations of encoder embeddings for a trained model.
# Loads model from a saved experiment directory, extracts features, and saves the plot.
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
from types import SimpleNamespace
from lora_utils import apply_lora 

# Add the root project directory to sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)


from sklearn.manifold import TSNE
from models.patchtst import build_patchtst_model
from data_loader.fine_tune_loader import get_fine_tune_loaders
from models.s3_module import S3Wrapper

def load_args(model_dir):
    with open(os.path.join(model_dir, "Args.json")) as f:
        args_dict = json.load(f)
    return SimpleNamespace(**args_dict)

def load_model(model_dir, args, device):
    model = build_patchtst_model(args)
    print(f"[INFO] finetune_mode = {args.finetune_mode}")
    # Apply LoRA if finetune_mode is 'lora'
    if args.finetune_mode in ["lora", "LP-lora"]:
        model = apply_lora(model, args)
    model.to(device)

    # Dummy forward to configure head
    if args.task_name == 'modulation':
        train_loader, _, test_loader, _, snr = get_fine_tune_loaders(
            os.path.join(args.data_dir, "combined_test_data.h5"),
            args.task_name, args.batch_size)
    else:
        train_loader, _, test_loader, _ = get_fine_tune_loaders(
            os.path.join(args.data_dir, "combined_test_data.h5"),
            args.task_name, args.batch_size)
    dummy_input = next(iter(train_loader))[0][:1].to(device)
    with torch.no_grad():
        encoder_output = model.model(past_values=dummy_input).last_hidden_state
    flattened_dim = encoder_output.numel() // encoder_output.size(0)

    model.head = torch.nn.Sequential(
        torch.nn.Flatten(start_dim=1),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(flattened_dim, 128),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(128, args.num_classes)
    )

    # Load the checkpoint
    checkpoint_path = os.path.join(model_dir, "best_model.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Rename keys only for LoRA models
    if args.finetune_mode in ["lora", "LP-lora"]:
        new_state_dict = {}
        for key, value in checkpoint.items():
            new_key = key
            
            # Handle LoRA keys - the saved keys are missing .weight suffix
            if any(lora_key in key for lora_key in ["lora_A", "lora_B"]):
                if key.endswith("lora_A"):
                    new_key = key + ".weight"
                elif key.endswith("lora_B"):
                    new_key = key + ".weight"
                # Handle cases where it might have orig_module in the key
                elif "lora_A.orig_module" in key:
                    new_key = key.replace("lora_A.orig_module.weight", "lora_A.weight")
                    new_key = new_key.replace("lora_A.orig_module.bias", "lora_A.bias")
                elif "lora_B.orig_module" in key:
                    new_key = key.replace("lora_B.orig_module.weight", "lora_B.weight")
                    new_key = new_key.replace("lora_B.orig_module.bias", "lora_B.bias")
            
            # Handle original linear layer weights - they should map to orig_module
            elif ".self_attn." in key and any(proj in key for proj in ["k_proj", "v_proj", "q_proj", "out_proj"]):
                if key.endswith(".weight") and "lora_" not in key:
                    new_key = key.replace(".weight", ".orig_module.weight")
                elif key.endswith(".bias") and "lora_" not in key:
                    new_key = key.replace(".bias", ".orig_module.bias")
            
            new_state_dict[new_key] = value
    else:
        new_state_dict = checkpoint  # Use original checkpoint for non-LoRA models

    # Load the state_dict
    try:
        model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError as e:
        print("Error loading state dict. Debugging info:")
        print("Model expects these LoRA keys:")
        model_keys = [k for k in model.state_dict().keys() if "lora_" in k]
        for k in sorted(model_keys)[:5]:  # Print first 5 for debugging
            print(f"  Expected: {k}")
        
        print("\nCheckpoint has these LoRA keys:")
        checkpoint_keys = [k for k in new_state_dict.keys() if "lora_" in k]
        for k in sorted(checkpoint_keys)[:5]:  # Print first 5 for debugging
            print(f"  Found: {k}")
        
        raise e
    
    model.eval()
    return model, test_loader

def extract_embeddings(model, loader, device, s3_module=None):
    features, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if s3_module:
                x = s3_module(x)
            enc_out = model.model(past_values=x).last_hidden_state
            emb = enc_out.flatten(start_dim=1)
            features.append(emb.cpu())
            labels.append(y.cpu())
    return torch.cat(features).numpy(), torch.cat(labels).numpy()

def plot_tsne(features, labels, save_path, task_name):
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)
    if task_name == "CellWiFi":
        labels_name = ['LTE', 'WiFi', 'DVB-T', '5G'] 
    if task_name == "UWB":
        labels_name = ['LOS', 'NLOS'] 
    if task_name == "SubGhz":
        labels_name = ['80211ah', 'Zigbee', 'Lora', 'Sigfox'] 
    if task_name == "TechRec":
        labels_name = ['80211ah', 'Zigbee', 'Lora', 'Sigfox', 'LTE', 'WiFi', 'DVB-T', '5G'] 
        
    plt.figure(figsize=(6, 6))
    for label in np.unique(labels):
        idx = labels == label
        plt.scatter(features_2d[idx, 0], features_2d[idx, 1], label=labels_name[label], s=10)
    plt.xlim(-80, 80)  
    plt.ylim(-80, 80)  
    plt.legend(fontsize = 12)
    #plt.title("t-SNE of Test Embeddings")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main(model_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = load_args(model_dir)
    print(args.finetune_mode)
    s3_module = None
    if hasattr(args, "enable_S3") and args.enable_S3:
        s3_module = S3Wrapper(
            num_channels=args.num_channels,
            num_layers=args.num_S3_layers,
            num_segments=args.num_segments,
            segment_multiplier=args.segment_multiplier,
            shuffle_vector_dim=args.shuffle_vector_dim,
            use_conv_w_avg=bool(args.use_conv_w_avg)
        ).to(device)

    model, test_loader = load_model(model_dir, args, device)
    features, labels = extract_embeddings(model, test_loader, device, s3_module)
    plot_tsne(features, labels, os.path.join(model_dir, "tsne_plot.pdf"), args.task_name)

if __name__ == "__main__":
    import sys
    assert len(sys.argv) == 2, "Usage: python generate_tsne_plot.py <model_directory>"
    main(sys.argv[1])