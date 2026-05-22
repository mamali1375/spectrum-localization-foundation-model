# data_loader/fine_tune_loader.py
# Data loaders for fine-tuning classification tasks.
# Supports task-based label filtering (SubGhz, CellWiFi, TechRec, UWB, modulation)
# and optional environment-based filtering for UWB data.
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch

class HDF5FineTuneDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        x = np.transpose(x, (1, 0))  # shape: [seq_len, num_channels]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def get_fine_tune_loaders(test_file_path, task_name, batch_size):
    label_map = {
        'SubGhz': [0, 1, 2, 3],
        'CellWiFi': [4, 5, 6, 7],
        'TechRec': [0, 1, 2, 3, 4, 5, 6, 7],
        'UWB': [8, 9],
        'modulation': list(range(10, 21))
    }

    with h5py.File(test_file_path, 'r') as f:
        data = f['data'][:]
        labels = f['labels'][:]
        snrs = f['SNR'][:] if 'SNR' in f and task_name == 'modulation' else None

    allowed_labels = label_map[task_name]
    mask = np.isin(labels, allowed_labels)
    data = data[mask]
    labels = labels[mask]
    if snrs is not None:
        snrs = snrs[mask]

    label_to_idx = {old: new for new, old in enumerate(sorted(allowed_labels))}
    labels = np.array([label_to_idx[l] for l in labels])

    indices = np.arange(len(data))
    train_idx, tmp_idx = train_test_split(indices, test_size=0.4, stratify=labels, random_state=42)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.5, stratify=labels[tmp_idx], random_state=42)

    X_train, y_train = data[train_idx], labels[train_idx]
    X_val, y_val = data[val_idx], labels[val_idx]
    X_test, y_test = data[test_idx], labels[test_idx]

    if task_name == 'modulation' and snrs is not None:
        snrs_test = snrs[test_idx]
        return (
            DataLoader(HDF5FineTuneDataset(X_train, y_train), batch_size=batch_size, shuffle=True),
            DataLoader(HDF5FineTuneDataset(X_val, y_val), batch_size=batch_size, shuffle=False),
            DataLoader(HDF5FineTuneDataset(X_test, y_test), batch_size=batch_size, shuffle=False),
            len(label_map[task_name]),
            snrs_test
        )
    else:
        return (
            DataLoader(HDF5FineTuneDataset(X_train, y_train), batch_size=batch_size, shuffle=True),
            DataLoader(HDF5FineTuneDataset(X_val, y_val), batch_size=batch_size, shuffle=False),
            DataLoader(HDF5FineTuneDataset(X_test, y_test), batch_size=batch_size, shuffle=False),
            len(label_map[task_name])
        )



class FilteredEnvironmentHDF5Dataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        x = np.transpose(x, (1, 0))
        x = torch.tensor(x, dtype=torch.float32)
        y = self.labels[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

def get_filtered_environment_dataloaders(data_dir, batch_size, allowed_environments=None, shuffle=True):

    label_map = {
        'SubGhz': [0, 1, 2, 3],
        'CellWiFi': [4, 5, 6, 7],
        'TechRec': [0, 1, 2, 3, 4, 5, 6, 7],
        'UWB': [8, 9],
        'modulation': list(range(10, 21))
    }
    allowed_labels = label_map['UWB']
    
    if allowed_environments is None:
        allowed_environments =  ['hallway']

    with h5py.File(data_dir, 'r') as f:
        # Load all data first
        all_data = f['data'][:]
        all_labels = f['labels'][:]
        all_environments = f['environment'][:]
        all_errors = f['error'][:]
        
        # Convert byte strings to regular strings for comparison
        env_strings = []
        for env in all_environments:
            if isinstance(env, bytes):
                env_strings.append(env.decode('utf-8'))
            else:
                env_strings.append(str(env))
        
        # Create mask for allowed environments
        mask = np.array([env in allowed_environments for env in env_strings])
        
        # Filter the data
        data = all_data[mask]
        labels = all_labels[mask]
        errors = all_errors[mask]
        environments = np.array(env_strings)[mask]

    label_to_idx = {old: new for new, old in enumerate(sorted(allowed_labels))}
    labels = np.array([label_to_idx[l] for l in labels])

    X_train, X_tmp, y_train, y_tmp, env_train, _ = train_test_split(
        data, labels, environments, test_size=0.4, random_state=42, stratify=labels
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
    )
    
    return (
        DataLoader(FilteredEnvironmentHDF5Dataset(X_train, y_train), batch_size=batch_size, shuffle=True),
        DataLoader(FilteredEnvironmentHDF5Dataset(X_val, y_val), batch_size=batch_size, shuffle=False),
        DataLoader(FilteredEnvironmentHDF5Dataset(X_test, y_test), batch_size=batch_size, shuffle=False),
        len(label_map['UWB']),
        env_train  
    )
