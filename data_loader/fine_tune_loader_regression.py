# data_loader/fine_tune_loader_regression.py
# Data loaders for fine-tuning regression tasks (UWB ranging error prediction).
# Filters UWB samples by environment and splits into train/val/test sets.
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class HDF5FineTuneRegressionDataset(Dataset):
    def __init__(self, data, errors, environments):
        self.data = data
        self.errors = errors
        self.environments = environments

    def __len__(self):
        return len(self.errors)

    def __getitem__(self, idx):
        env_map = {'iiot19': 0,
            'iiot20': 1,
            'office': 2,
            'hallway': 3,
            'hallway1st': 4,
            'lab': 5,
            'nan': -1}
        
        x = self.data[idx]
        y = self.errors[idx]
        env_str = self.environments[idx]
        if isinstance(env_str, bytes):
            env_str = env_str.decode("utf-8")
        e = env_map[env_str]
        x = np.transpose(x, (1, 0))  # shape: [seq_len, channels]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(e, dtype=torch.long)

def get_fine_tune_loaders_regression(h5_path, batch_size):
    with h5py.File(h5_path, 'r') as f:
        data = f['data'][:]
        labels = f['labels'][:]
        errors = f['error'][:]
        environments = f['environment'][:]

    # Filter for UWB classes only [8, 9]
    uwb_mask = np.isin(labels, [8, 9]) & ~np.isnan(errors)
    data = data[uwb_mask]
    errors = errors[uwb_mask]
    environments = environments[uwb_mask]

    X_train, X_tmp, y_train, y_tmp, e_train, e_tmp = train_test_split(data, errors, environments, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test, e_val, e_test = train_test_split(X_tmp, y_tmp, e_tmp, test_size=0.5, random_state=42)

    return (
        DataLoader(HDF5FineTuneRegressionDataset(X_train, y_train, e_train), batch_size=batch_size, shuffle=True),
        DataLoader(HDF5FineTuneRegressionDataset(X_val, y_val, e_val), batch_size=batch_size, shuffle=False),
        DataLoader(HDF5FineTuneRegressionDataset(X_test, y_test, e_test), batch_size=batch_size, shuffle=False)
    )


# Returns UWB environment based filtered data in supervised way (label, env, and data included)
class FilteredEnvironmentHDF5Dataset(Dataset):
    def __init__(self, data, errors, environments):
        self.data = data
        self.errors = errors
        self.environments = environments

        
        print(f"Loaded {len(self.data)} samples from environments: {np.unique(self.environments)}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):

        env_map = {'iiot19': 0,
            'iiot20': 1,
            'office': 2,
            'hallway': 3,
            'hallway1st': 4,
            'lab': 5,
            'nan': -1}
        
        x = self.data[idx]
        x = np.transpose(x, (1, 0))
        x = torch.tensor(x, dtype=torch.float32)
        
        y = self.errors[idx]
        env_str = self.environments[idx]
        e = env_map[env_str]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(e, dtype=torch.long)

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



    X_train, X_tmp, y_train, y_tmp, e_train, e_tmp = train_test_split(data, errors, environments, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test, e_val, e_test = train_test_split(X_tmp, y_tmp, e_tmp, test_size=0.5, random_state=42)
    
    return (
        DataLoader(FilteredEnvironmentHDF5Dataset(X_train, y_train, e_train), batch_size=batch_size, shuffle=True),
        DataLoader(FilteredEnvironmentHDF5Dataset(X_val, y_val, e_val), batch_size=batch_size, shuffle=False),
        DataLoader(FilteredEnvironmentHDF5Dataset(X_test, y_test, e_test), batch_size=batch_size, shuffle=False)
    )