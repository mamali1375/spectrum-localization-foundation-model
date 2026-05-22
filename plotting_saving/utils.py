# plotting_saving/utils.py
# Utility functions for saving model configs, training logs, loss plots,
# confusion matrices, and accuracy/MAE vs. data percentage plots.
import json
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

def save_model_config(config, path):
    if hasattr(config, "to_dict"):
        data = config.to_dict()
    elif isinstance(config, dict):
        data = config
    else:
        data = vars(config)  # for argparse.Namespace or similar

    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def save_training_log(train_losses, val_losses, path):
    df = pd.DataFrame({'Train Loss': train_losses, 'Val Loss': val_losses})
    df.to_csv(path, index=False)

def save_training_plot(train_losses, val_losses, path):
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(path)
    plt.close()

def save_confusion_matrix(cm, num_classes, path):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    plt.savefig(path)
    plt.close()

def plot_accuracy_vs_data_percentage(percentages, accuracies, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(percentages, accuracies, marker='o')
    plt.xlabel("Percentage of Training Data Used")
    plt.ylabel("Test Accuracy")
    plt.grid(True)
    plt.xticks(percentages)
    plt.savefig(save_path)
    plt.close()


def plot_mae_vs_data_percentage(percentages, mae_values, save_path):
    plt.figure()
    plt.plot(percentages, mae_values, marker='o')
    plt.xlabel('Training Data Percentage')
    plt.ylabel('Test MAE')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()