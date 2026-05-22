# data_loader/unsupervised_loader.py
# Data loaders for self-supervised (masked) pretraining.
# Supports optional label filtering and environment-based filtering for UWB data.
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np


class UnsupervisedHDF5Dataset(Dataset):
    def __init__(self, file_path, filter_labels):
        with h5py.File(file_path, 'r') as f:
            self.data = f['data'][:] 
            self.labels = f['labels'][:] 
        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)
        labels_array = self.labels[:]
        if filter_labels:
            mask = labels_array != 1
            self.indices = np.where(mask)[0]
            print("data filtered for label")
        else:
            # Use all data without filtering
            self.indices = np.arange(len(labels_array))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        x = self.data[actual_idx].numpy()
        x = np.transpose(x, (1, 0))
        x = torch.tensor(x, dtype=torch.float32)
        return x

def get_unsupervised_dataloaders(data_dir, batch_size, shuffle=True, filter_data = False):
    """
    Loads the train and val datasets from .h5 files.

    Args:
        data_dir (str): Directory where HDF5 files are stored.
        batch_size (int): Batch size for data loaders.
        shuffle (bool): Whether to shuffle the datasets (only affects train).

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_dataset = UnsupervisedHDF5Dataset(os.path.join(data_dir, 'combined_train_data.h5'), filter_data)
    val_dataset = UnsupervisedHDF5Dataset(os.path.join(data_dir, 'combined_valid_data.h5'), filter_data)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader



# Returns UWB environment based filtered data in supervised way (label, env, and data included)
class FilteredEnvironmentHDF5Dataset(Dataset):
    def __init__(self, file_path, allowed_environments=None):
        """
        Dataset that filters data based on environment values.
        
        Args:
            file_path (str): Path to the HDF5 file
            allowed_environments (list): List of allowed environment strings
                                       (default: ['iiot19', 'iiot20', 'office'])
        """
        if allowed_environments is None:
            allowed_environments = ['iiot19', 'iiot20', 'office']
        
        with h5py.File(file_path, 'r') as f:
            # Load all data first
            all_data = f['data'][:]
            all_labels = f['labels'][:]
            all_environments = f['environment'][:]
            
            # Convert byte strings to regular strings for comparison
            env_strings = []
            for env in all_environments:
                if isinstance(env, bytes):
                    env_strings.append(env.decode('utf-8'))
                else:
                    env_strings.append(str(env))
            
            # Create mask: include all NaN environments + allowed specific environments
            mask = np.array([
                env == 'nan' or env in allowed_environments 
                for env in env_strings
            ])
            
            # Filter the data
            self.data = all_data[mask]
            self.labels = all_labels[mask]
            self.environments = np.array(env_strings)[mask]
        
        # Convert to torch tensor
        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)
        
        print(f"Loaded {len(self.data)} samples. Environment distribution: {dict(zip(*np.unique(self.environments, return_counts=True)))}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx].numpy()
        x = np.transpose(x, (1, 0))
        x = torch.tensor(x, dtype=torch.float32)
        
        # Return data, label, and environment (in case you need them)
        return x, self.labels[idx], self.environments[idx]

def get_filtered_environment_dataloaders(data_dir, batch_size, allowed_environments=None, shuffle=True):
    """
    Loads the train and val datasets from .h5 files, filtering by environment.
    
    Args:
        data_dir (str): Directory where HDF5 files are stored.
        batch_size (int): Batch size for data loaders.
        allowed_environments (list): List of allowed environment strings
                                   (default: ['iiot19', 'iiot20', 'office'])
        shuffle (bool): Whether to shuffle the datasets (only affects train).
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    if allowed_environments is None:
        allowed_environments = ['iiot19', 'iiot20', 'office']
    
    train_dataset = FilteredEnvironmentHDF5Dataset(
        os.path.join(data_dir, 'combined_train_data.h5'), 
        allowed_environments=allowed_environments
    )
    val_dataset = FilteredEnvironmentHDF5Dataset(
        os.path.join(data_dir, 'combined_valid_data.h5'), 
        allowed_environments=allowed_environments
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


# Returns UWB environment based filtered data but in unsupervised way (no label, no env, only data included)
    
class FilteredEnvironmentUnsupervisedHDF5Dataset(Dataset):
    def __init__(self, file_path, allowed_environments=None):
        """
        Unsupervised version that only returns filtered data without labels.
        """
        if allowed_environments is None:
            allowed_environments = ['iiot19', 'iiot20', 'office']
        
        with h5py.File(file_path, 'r') as f:
            all_data = f['data'][:]
            all_environments = f['environment'][:]
            
            # Convert byte strings to regular strings for comparison
            env_strings = []
            for env in all_environments:
                if isinstance(env, bytes):
                    env_strings.append(env.decode('utf-8'))
                else:
                    env_strings.append(str(env))
            
            # Create mask: include all NaN environments + allowed specific environments
            mask = np.array([
                env == 'nan' or env in allowed_environments 
                for env in env_strings
            ])
            
            # Filter the data
            self.data = all_data[mask]
        
        self.data = torch.tensor(self.data, dtype=torch.float32)
        print(f"Loaded {len(self.data)} samples with filtered environments")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx].numpy()
        x = np.transpose(x, (1, 0))
        x = torch.tensor(x, dtype=torch.float32)
        return x

def get_filtered_unsupervised_dataloaders(data_dir, batch_size, allowed_environments=None, shuffle=True):
    """
    Unsupervised version that only returns filtered data without labels.
    """
    if allowed_environments is None:
        allowed_environments = ['iiot19', 'iiot20', 'office']
    
    train_dataset = FilteredEnvironmentUnsupervisedHDF5Dataset(
        os.path.join(data_dir, 'combined_train_data.h5'), 
        allowed_environments=allowed_environments
    )
    val_dataset = FilteredEnvironmentUnsupervisedHDF5Dataset(
        os.path.join(data_dir, 'combined_valid_data.h5'), 
        allowed_environments=allowed_environments
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader