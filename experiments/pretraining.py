# experiments/pretraining.py
# Self-supervised masked pretraining of PatchTST on unlabelled time-series data.
# Trains with AdamW, ReduceLROnPlateau scheduler, and early stopping.
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from plotting_saving.utils import save_model_config, save_training_plot, save_training_log
from models.patchtst import build_patchtst_model
from data_loader.unsupervised_loader import get_unsupervised_dataloaders, get_filtered_unsupervised_dataloaders

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, save_path='best_model.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.save_path = save_path

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.save_path)
        else:
            self.counter += 1
            if self.verbose:
                print(f'Validation loss not improved ({self.counter}/{self.patience})')
            if self.counter >= self.patience:
                self.early_stop = True

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    losses = []
    for x in dataloader:
        x = x.to(device)
        
        # According to the documentation:
        # past_values shape: (batch_size, sequence_length, num_input_channels)
        # past_observed_mask shape: (batch_size, sequence_length, num_input_channels)

        # Create mask with the same shape as x
        # 1 for observed values (non-zero), 0 for missing values (zeros)
        past_observed_mask = (x != 0).float()  # Convert boolean to float
        past_observed_mask = past_observed_mask.to(device)
        # Forward pass with correctly shaped mask
        outputs = model(past_values=x, past_observed_mask=past_observed_mask)
        loss = outputs.loss
        
        # Backward and optimize
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return np.mean(losses)

def validate_one_epoch(model, dataloader, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for x in dataloader:
            x = x.to(device)
            
            # Create mask with the same shape as x
            # 1 for observed values (non-zero), 0 for missing values (zeros)
            past_observed_mask = (x != 0).float()  # Convert boolean to float
            past_observed_mask = past_observed_mask.to(device)
            # Forward pass with correctly shaped mask
            outputs = model(past_values=x, past_observed_mask=past_observed_mask)
            loss = outputs.loss
            
            losses.append(loss.item())
    return np.mean(losses)

def run_pretraining(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load data
    train_loader, val_loader = get_unsupervised_dataloaders(args.data_dir, args.batch_size, filter_data = args.filter_data)
    #train_loader, val_loader = get_filtered_unsupervised_dataloaders(args.data_dir, args.batch_size, allowed_environments = ['iiot19, iiot20'])
    
    # Load model
    model = build_patchtst_model(args)
    model.to(device)

    # Save model config
    os.makedirs(args.output_dir, exist_ok=True)
    save_model_config(args, os.path.join(args.output_dir, "Args.json"))

    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=args.lr_patience, factor=args.lr_factor)
    early_stopper = EarlyStopping(patience=args.patience, save_path=os.path.join(args.output_dir, 'best_model.pth'))

    train_losses, val_losses = [], []

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, device)

        scheduler.step(val_loss)
        early_stopper(val_loss, model)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"[Epoch {epoch+1}] Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if early_stopper.early_stop:
            print("Early stopping triggered.")
            break

    # Save logs
    save_training_log(train_losses, val_losses, os.path.join(args.output_dir, 'training_log.csv'))
    save_training_plot(train_losses, val_losses, os.path.join(args.output_dir, 'training_plot.pdf'))

