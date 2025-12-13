import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class StockDataset(Dataset):
    def __init__(self, X_path, y_path):
        self.X = np.load(X_path).astype(np.float32)
        self.y = np.load(y_path).astype(np.float32)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

def get_dataloaders(ticker, data_dir="data/sequences", batch_size=32, model_type="baseline"):
    """
    Creates DataLoaders for train, val, and test sets.
    model_type: 'baseline' or 'hybrid'
    """
    
    # Construct paths
    base_path = os.path.join(data_dir, f"{ticker}_{model_type}")
    
    train_dataset = StockDataset(f"{base_path}_X_train.npy", f"{base_path}_y_train.npy")
    val_dataset = StockDataset(f"{base_path}_X_val.npy", f"{base_path}_y_val.npy")
    test_dataset = StockDataset(f"{base_path}_X_test.npy", f"{base_path}_y_test.npy")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader