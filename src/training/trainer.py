import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Trainer:
    def __init__(self, model, train_loader, val_loader, learning_rate=0.001, patience=10, checkpoint_dir="outputs/models", model_name="model"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        self.model_name = model_name
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

    def train(self, epochs=100):
        best_val_loss = float('inf')
        patience_counter = 0
        
        logger.info(f"Starting training for {self.model_name} on {self.device}...")
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_losses = []
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                # y_batch is (batch, 1) or (batch). Ensure shape match.
                # outputs is (batch, 1) from model
                loss = self.criterion(outputs.squeeze(), y_batch.squeeze())
                loss.backward()
                self.optimizer.step()
                
                train_losses.append(loss.item())
            
            avg_train_loss = np.mean(train_losses)
            
            # Validation
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for X_batch, y_batch in self.val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    outputs = self.model(X_batch)
                    loss = self.criterion(outputs.squeeze(), y_batch.squeeze())
                    val_losses.append(loss.item())
            
            avg_val_loss = np.mean(val_losses)
            
            logger.info(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
            
            # Early Stopping & Checkpointing
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, f"{self.model_name}_best.pth"))
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping triggered at epoch {epoch+1}")
                    break
        
        logger.info("Training complete.")