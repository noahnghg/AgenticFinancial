from src.data_pipeline.fetcher import DataFetcher
from src.data_pipeline.cleaner import DataCleaner
from src.data_pipeline.feature_builder import FeatureBuilder
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

def main():
    logger.info("Starting full data pipeline...")
    
    # 1. Fetch Data (Prices + Sentiment)
    logger.info("--- Step 1: Fetching Data ---")
    fetcher = DataFetcher()
    fetcher.run_ingestion()
    
    # 2. Clean & Compute Indicators
    logger.info("--- Step 2: Cleaning & Computing Indicators ---")
    cleaner = DataCleaner()
    cleaner.run_cleaning()
    
    # 3. Build Features & Sequences
    logger.info("--- Step 3: Building Features ---")
    builder = FeatureBuilder()
    builder.run_building()
    
    logger.info("Data pipeline completed successfully.")

if __name__ == "__main__":
    main()
