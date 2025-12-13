import numpy as np
from sklearn.metrics import mean_squared_error, f1_score

def calculate_mse(y_true, y_pred):
    """Mean Squared Error"""
    return mean_squared_error(y_true, y_pred)

def calculate_mda(y_true, y_pred):
    """
    Mean Directional Accuracy.
    Checks if the predicted direction matches the actual direction.
    """
    y_true_dir = np.sign(y_true)
    y_pred_dir = np.sign(y_pred)
    
    # We consider 0 as no change. 
    # If both are 0, it's a match.
    # If one is 0 and other is not, it's a mismatch (unless we handle 0 specifically).
    # For simplicity, strict equality of sign.
    
    matches = (y_true_dir == y_pred_dir)
    return np.mean(matches)

def calculate_f1(y_true, y_pred):
    """
    F1 Score for direction classification.
    Classes: 1 (Up), -1 (Down). We can map 0 to Down or handle separately.
    Here we treat > 0 as 1, <= 0 as 0 for binary classification.
    """
    y_true_bin = (y_true > 0).astype(int)
    y_pred_bin = (y_pred > 0).astype(int)
    
    return f1_score(y_true_bin, y_pred_bin, average='binary')