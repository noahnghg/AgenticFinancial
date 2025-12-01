"""
Data loading utilites for stock price prediction models.

this code provides pytorch dataset and dataloader utilites
for loading preprocessed stock sequence data for .npy files.

the .npy files created by the data preprocessing scripts:
- x files: input sequence (60 days, features)
- y files: target return (day 61)
CPSC 571
Author: karanjot bassi
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class StockDataset(Dataset):
    """
    pytorch dataset for stock price prediction sequences.

    loads preprocessed .npy files containing input sequences and target returns.

    data is already:
    - normalized (all features scaled between 0 and 1)
    - sequenced (60 days input, 1 day target)
    - split into train/val/test sets
    """

    def __init__(self, X_path, y_path):
        """
        Initializes dataset by loading .npy files.

        Args:
            X_path (str): Path to the .npy file containing input sequences.
            y_path (str): Path to the .npy file containing target returns.

        raises:
            FileNotFoundError: If either X_path or y_path does not exist.
            valueError: If the loaded data shapes are inconsistent.

        Notes**: Files are loaded into memory as numpy arrays. if dataset gets large (>10GB) we would need to
        consider lazy loading or memory mapping. 
        """

        # validate file paths
        if not os.path.exists(X_path):
            raise FileNotFoundError(f"Input data file not found: {X_path}")
        if not os.path.exists(y_path):
            raise FileNotFoundError(f"Target data file not found: {y_path}")
        
        # load .npy files into memory
        # files should be created by data preprocessing scripts
        self.X = np.load(X_path) # shape: (num_samples, 60, num_features)
        self.y = np.load(y_path) # shape: (num_samples, 1)

        # validate data shapes
        if len(self.X) != len(self.y):
            raise ValueError(f"Input and target data length mismatch: {len(self.X)} vs {len(self.y)}")
        
        # store metadata for debugging
        self.num_samples = len(self.X)
        self.sequence_length = self.X.shape[1] # should be 60
        self.num_features = self.X.shape[2] # 11 for baseline, 14 for hybrid

        def __len__(self):
            """
            Returns the number of samples in the dataset.

            called by pytorch dataloader to get dataset size.
            Returns:
                int: Number of samples in the dataset.
            """
            return self.num_samples
        
        def __getitem__(self, idx):
            """
            get single sample from dataset.

            this is called by pytorch dataloader during batching. - returns one sample at a time.

            args:
                idx (int): Index of the sample to retrieve.
            returns:
                tuple: (input_sequence, target_return)
                    input_sequence (torch.Tensor): Tensor of shape (60, num_features)
                    target_return (torch.Tensor): Tensor of shape (1,)
            """
            # get sample from numpy arrays
            X_sample = self.X[idx] # shape: (60, num_features)
            y_sample = self.y[idx] # shape: (1,)

            # convert numpy arrays to torch tensors
            # float32 for model compatibility
            X_tensor = torch.FloatTensor(X_sample)
            y_tensor = torch.FloatTensor(y_sample)

            return X_tensor, y_tensor
        
        def get_info(self):
            """
            Get info about the dataset

            returns: dict: dataset metadata
            """
            return {
                "num_samples": self.num_samples,
                "sequence_length": self.sequence_length,
                "num_features": self.num_features, 
                "input_shape": self.X.shape,
                "target_shape": self.y.shape
            }
        
def create_dataloader(X_train_path, y_train_path,
                      X_val_path, y_val_path,
                      X_test_path, y_test_path,
                      batch_size=32, num_workers=0):
    """
    Create train, validation, and test data loaders from .npy files.
    
    Dataloaders handle:
    - batching: groups samples into batches for training
    - shuffling: randomizes sample order each epoch for training
    - parallel loading: uses multiple workers to load data faster
    Args:
        X_train_path (str): Path to training input .npy file.
        y_train_path (str): Path to training target .npy file.
        X_val_path (str): Path to validation input .npy file.
        y_val_path (str): Path to validation target .npy file.
        X_test_path (str): Path to test input .npy file.
        y_test_path (str): Path to test target .npy file.
        batch_size (int, optional): Batch size for data loaders. Defaults to 32.
        
    returns:
        tuple: (train_loader, val_loader, test_loader)
            train_loader (DataLoader): DataLoader for training data.
            val_loader (DataLoader): DataLoader for validation data.
            test_loader (DataLoader): DataLoader for test data.
    """

    # Create Datasets
    print("Loading datasets...")
    train_dataset = StockDataset(X_train_path, y_train_path)
    val_dataset = StockDataset(X_val_path, y_val_path)
    test_dataset = StockDataset(X_test_path, y_test_path)

    print(f" Train samples: {len(train_dataset)}")
    print(f" Val samples: {len(val_dataset)}")
    print(f" Test samples: {len(test_dataset)}")

    # create DataLoaders
    # dataloaders handle batching, shuffling, parallel loading
    print(f"\nCreating DataLoaders with batch size {batch_size}...")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"Train DataLoader batches: {len(train_loader)}")
    print(f"Val DataLoader batches: {len(val_loader)}")
    print(f"Test DataLoader batches: {len(test_loader)}")

    return train_loader, val_loader, test_loader