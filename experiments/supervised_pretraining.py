# experiments/supervised_pretraining.py
# Supervised pretraining of PatchTST for classification using labelled HDF5 data.
# Produces a trained classification model with confusion matrix and training logs.
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from torch import nn

from models.patchtst import build_patchtst_model
from data_loader.supervised_loader import get_supervised_dataloaders
from plotting_saving.utils import (
    save_model_config, save_training_log, save_training_plot, save_confusion_matrix
)

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, save_path='best_model.pth'):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')
        self.save_path = save_path
        self.early_stop = False
        self.verbose = verbose

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.save_path)
        else:
            self.counter += 1
            if self.verbose:
                print(f"No improvement: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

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
    total_loss = 0
    preds, targets = [], []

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

def run_supervised_pretraining(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_supervised_dataloaders(
        args.data_dir, args.batch_size, shuffle=True)

    model = build_patchtst_model(args)
    model.to(device)

    os.makedirs(args.output_dir, exist_ok=True)
    save_model_config(model.config, os.path.join(args.output_dir, 'model_config.json'))

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=args.lr_patience, factor=args.lr_factor)
    early_stopper = EarlyStopping(patience=args.patience, save_path=os.path.join(args.output_dir, 'best_model.pth'))

    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        scheduler.step(val_loss)
        early_stopper(val_loss, model)
        if early_stopper.early_stop:
            print("Early stopping.")
            break

    # Reload best model
    model.load_state_dict(torch.load(os.path.join(args.output_dir, 'best_model.pth')))

    # Test evaluation and CM
    _, _, test_preds, test_targets = validate(model, test_loader, device)
    cm = confusion_matrix(test_targets, test_preds)

    save_confusion_matrix(cm, args.num_classes, os.path.join(args.output_dir, 'confusion_matrix.pdf'))
    save_training_log(train_losses, val_losses, os.path.join(args.output_dir, 'training_log.csv'))
    save_training_plot(train_losses, val_losses, os.path.join(args.output_dir, 'training_plot.pdf'))
