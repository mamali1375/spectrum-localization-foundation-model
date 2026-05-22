# data_loader/supervised_loader.py
# Data loader for supervised pretraining from pre-split HDF5 files
# (combined_train_data.h5, combined_valid_data.h5, combined_test_data.h5).
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np

class SupervisedHDF5Dataset(Dataset):
    def __init__(self, file_path):
        with h5py.File(file_path, 'r') as f:
            self.data = f['data'][:]
            self.labels = f['labels'][:]
        
        # Ensure data is in float32 and labels are int64 for PyTorch
        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx].numpy()      
        x = np.transpose(x, (1, 0))      
        x = torch.tensor(x, dtype=torch.float32)
    
        label = self.labels[idx]
        return x, label

def get_supervised_dataloaders(data_dir, batch_size=64, shuffle=True):
    """
    Loads the train, val, and test datasets from .h5 files.

    Args:
        data_dir (str): Directory where HDF5 files are stored.
        batch_size (int): Batch size for data loaders.
        shuffle (bool): Whether to shuffle the datasets (only affects train).

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_dataset = SupervisedHDF5Dataset(os.path.join(data_dir, 'combined_train_data.h5'))
    val_dataset   = SupervisedHDF5Dataset(os.path.join(data_dir, 'combined_valid_data.h5'))
    test_dataset  = SupervisedHDF5Dataset(os.path.join(data_dir, 'combined_test_data.h5'))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
