"""
Baseline LSTm Model for stock price prediction. 

Module implements a 2-layer LSTM netwok that predicts next-day 
stock returns using historical price data and technical indicators.

Input: 60 days of historical data with 11 features per day
Output: Predicted return for day 61

CPSC 571
"""

import torch
import torch.nn as nn

class BaselineLSTM(nn.Module):
    def __init__(self, input_size=11, hidden_size=128, num_layers=2, dropout=0.2):
        super(BaselineLSTM, self).__init__()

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
        self.fc1 = nn.linear(in_features=hidden_size, out_features=64) # compresses lstm output

        # Fully connected output layer: 64 -> 1 (final prediction)
        self.fc2 = nn.linear(in_features=64, out_features=1)
        # Activation function
        self.relu = nn.ReLU() # ReLU activation for non-linearity
        # Dropout layer for regularization
        self.dropout_layer = nn.Dropout(p = dropout)

    def forward(self, x):
