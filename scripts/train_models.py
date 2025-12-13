import torch
from src.models.lstm_baseline import LSTMBaseline
from src.models.lstm_hybrid import LSTMHybrid
from src.models.data_loader import get_dataloaders
from src.training.trainer import Trainer
from src.training.evaluator import Evaluator, compare_models
from src.globals import TICKERS
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

def train_and_evaluate(ticker):
    logger.info(f"=== Processing {ticker} ===")
    
    # --- Baseline Model ---
    logger.info(f"Training Baseline Model for {ticker}...")
    train_loader, val_loader, test_loader = get_dataloaders(ticker, model_type="baseline")
    
    model_base = LSTMBaseline()
    trainer_base = Trainer(model_base, train_loader, val_loader, model_name=f"{ticker}_baseline")
    trainer_base.train()
    
    # Load best model for evaluation
    model_base.load_state_dict(torch.load(f"outputs/models/{ticker}_baseline_best.pth"))
    evaluator_base = Evaluator(model_base, test_loader)
    results_base = evaluator_base.evaluate()
    
    # --- Hybrid Model ---
    logger.info(f"Training Hybrid Model for {ticker}...")
    train_loader_hyb, val_loader_hyb, test_loader_hyb = get_dataloaders(ticker, model_type="hybrid")
    
    model_hyb = LSTMHybrid()
    trainer_hyb = Trainer(model_hyb, train_loader_hyb, val_loader_hyb, model_name=f"{ticker}_hybrid")
    trainer_hyb.train()
    
    # Load best model for evaluation
    model_hyb.load_state_dict(torch.load(f"outputs/models/{ticker}_hybrid_best.pth"))
    evaluator_hyb = Evaluator(model_hyb, test_loader_hyb)
    results_hyb = evaluator_hyb.evaluate()
    
    # --- Comparison ---
    compare_models(results_base, results_hyb)

def main():
    for ticker in TICKERS:
        try:
            train_and_evaluate(ticker)
        except Exception as e:
            logger.error(f"Failed to process {ticker}: {e}")

if __name__ == "__main__":
    main()
