import torch
import numpy as np
import pandas as pd
from scipy import stats
from src.utils.metrics import calculate_mse, calculate_mda, calculate_f1
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Evaluator:
    def __init__(self, model, test_loader, device=None):
        self.model = model
        self.test_loader = test_loader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate(self):
        self.model.eval()
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch = X_batch.to(self.device)
                outputs = self.model(X_batch)
                
                predictions.extend(outputs.squeeze().cpu().numpy())
                actuals.extend(y_batch.numpy())
                
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        mse = calculate_mse(actuals, predictions)
        mda = calculate_mda(actuals, predictions)
        f1 = calculate_f1(actuals, predictions)
        
        return {
            "mse": mse,
            "mda": mda,
            "f1": f1,
            "predictions": predictions,
            "actuals": actuals
        }

def compare_models(baseline_results, hybrid_results):
    """
    Performs statistical comparison between baseline and hybrid results.
    """
    logger.info("--- Model Comparison ---")
    
    # Metrics Comparison
    logger.info(f"MSE: Baseline={baseline_results['mse']:.6f}, Hybrid={hybrid_results['mse']:.6f}")
    logger.info(f"MDA: Baseline={baseline_results['mda']:.4f}, Hybrid={hybrid_results['mda']:.4f}")
    logger.info(f"F1 : Baseline={baseline_results['f1']:.4f}, Hybrid={hybrid_results['f1']:.4f}")
    
    # Statistical Test (Paired t-test on squared errors)
    base_errors = (baseline_results['actuals'] - baseline_results['predictions']) ** 2
    hyb_errors = (hybrid_results['actuals'] - hybrid_results['predictions']) ** 2
    
    t_stat, p_value = stats.ttest_rel(base_errors, hyb_errors)
    
    logger.info(f"Paired t-test (MSE): t={t_stat:.4f}, p={p_value:.4f}")
    if p_value < 0.05:
        logger.info("Difference is statistically significant (p < 0.05).")
    else:
        logger.info("Difference is NOT statistically significant.")
        
    return {
        "t_stat": t_stat,
        "p_value": p_value
    }