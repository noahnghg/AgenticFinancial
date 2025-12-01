"""

*** Exact same code as lstm_baseline.py, but takes 14 features ***
Hybrid LSTm Model for stock price prediction. 

Module implements a 2-layer LSTM netwok that predicts next-day 
stock returns using historical price data and technical indicators.

Input: 60 days of historical data with 14 features per day
Output: Predicted return for day 61

CPSC 571
Author: karanjot bassi
"""

import torch
import torch.nn as nn

class HybridLSTM(nn.Module):
    """
    Hyrbrid LSTM model for stock price prediction. Price + technical indicators.
    Input: 14 features (e.g., OHLCV + 6 technical indicators + 3 sentiment features)
    Output: Predicted return for next day
    2-layer LSTM with hidden size 128, ReLU activations, and dropout for regularization.
    2 fully connected layers to map LSTM output to final prediction.
    """

    def __init__(self, input_size=14, hidden_size=128, num_layers=2, dropout=0.2):
        """
        Initializes the BaselineLSTM model.
        Args:
            input_size (int): Number of input features per time step.
            hidden_size (int): Number of features in the hidden state of the LSTM.
            num_layers (int): Number of stacked LSTM layers.
            dropout (float): Dropout probability for regularization.

        raises:
            ValueError: If input_size or hidden_size is less than 1.
        """
        super(HybridLSTM, self).__init__()

        # validate inputs 
        if input_size < 1:
            raise ValueError("input_size must be >= 1, got {input_size}")
        if hidden_size < 1:
            raise ValueError("hidden_size must be >= 1, got {hidden_size}")
        
        #store config for saving/loading
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)

        # Fully connected output laye: 128 -> 64
        self.fc1 = nn.Linear(in_features=hidden_size, out_features=64) # compresses lstm output

        # Fully connected output layer: 64 -> 1 (final prediction)
        self.fc2 = nn.Linear(in_features=64, out_features=1)
        # Activation function
        self.relu = nn.ReLU() # ReLU activation for non-linearity
        # Dropout layer for regularization
        self.dropout_layer = nn.Dropout(p = dropout)



    def forward(self, x):
        """
        Forward pass: Processes input through LSTM and fully connected layers to produce output.
        Called automatically when model is invoked: model(input_data)
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_size)
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1) representing predicted returns.
        """
        # LSTM processing
        lstm_out, (h_n, c_n) = self.lstm(x)
        # Take output from last time step
        last_output = lstm_out[:, -1, :]
        # Fully connected layers with ReLU and Dropout
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout_layer(out)
        # Final output layer
        out = self.fc2(out)
        return out
    

    def get_model_info(self):
        """
        Gets model configuration and parameter counts.
        Returns:
            dict: Dictionary containing model configuration and parameter counts.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_type": "BaselineLSTM",
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "total_params": total_params,
            "trainable_params": trainable_params
        }



# # TESTING
# if __name__ == "__main__":
#     print("="*60)
#     print("Testing BaselineLSTM Model")
#     print("="*60)
    
#     # Create model
#     model = HybridLSTM(input_size=14, hidden_size=128, num_layers=2, dropout=0.2)
#     print("\n✓ Model created successfully")
    
#     # Print model architecture
#     print("\nModel Architecture:")
#     print(model)
    
#     # Print parameter counts
#     info = model.get_model_info()
#     print(f"\nModel Info:")
#     print(f"  Total parameters: {info['total_params']:,}")
#     print(f"  Trainable parameters: {info['trainable_params']:,}")
    
#     # Test with dummy data
#     print("\n" + "="*60)
#     print("Testing Forward Pass")
#     print("="*60)
    
#     batch_size = 32
#     sequence_length = 60
#     num_features = 11
    
#     # Create random input (simulating real data)
#     dummy_input = torch.randn(batch_size, sequence_length, num_features)
#     print(f"\nInput shape: {dummy_input.shape}")
    
#     # Forward pass
#     model.eval()  # Set to evaluation mode (disables dropout)
#     with torch.no_grad():  # Don't compute gradients (faster, less memory)
#         predictions = model(dummy_input)
    
#     print(f"Output shape: {predictions.shape}")
    
#     # Verify output is valid
#     assert predictions.shape == (batch_size, 1), "Output shape incorrect!"
#     assert not torch.isnan(predictions).any(), "Output contains NaN!"
#     assert not torch.isinf(predictions).any(), "Output contains infinity!"
    
#     print(f"\nSample predictions (first 5):")
#     print(predictions[:5].squeeze().numpy())
    
#     print("\n" + "="*60)
#     print("ALL TESTS PASSED - Model works correctly!")
#     print("="*60)