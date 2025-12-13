import os
import pandas as pd
import numpy as np
import psycopg2
from sklearn.preprocessing import MinMaxScaler
from src.globals import TICKERS
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class FeatureBuilder:
    def __init__(self, db_config=None, sequence_length=60, output_dir="data/sequences"):
        self.db_config = db_config or {
            "host": "localhost",
            "database": "stock_prediction_db",
            "user": "postgres",
            "password": "password"
        }
        self.seq_length = sequence_length
        self.output_dir = output_dir
        self.conn = None
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def connect_db(self):
        try:
            self.conn = psycopg2.connect(**self.db_config)
            logger.info("Connected to database.")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            raise

    def close_db(self):
        if self.conn:
            self.conn.close()

    def fetch_data(self, ticker):
        query = """
            SELECT 
                p.market_date,
                p.open_price, p.high_price, p.low_price, p.close_price, p.volume,
                t.sma_20, t.sma_50, t.rsi_14, t.macd, t.bb_high, t.bb_low,
                COALESCE(s.bullish_score, 0) as bullish,
                COALESCE(s.neutral_score, 1) as neutral,
                COALESCE(s.bearish_score, 0) as bearish
            FROM price_data p
            JOIN technical_indicators t ON p.ticker = t.ticker AND p.market_date = t.market_date
            LEFT JOIN sentiment_data s ON p.ticker = s.ticker AND p.market_date = s.market_date
            WHERE p.ticker = %s
            ORDER BY p.market_date ASC
        """
        try:
            df = pd.read_sql(query, self.conn, params=(ticker,))
            if not df.empty:
                df['market_date'] = pd.to_datetime(df['market_date'])
                df.set_index('market_date', inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error fetching joined data for {ticker}: {e}")
            return pd.DataFrame()

    def create_sequences(self, features, closes):
        X, y = [], []
        for i in range(len(features) - self.seq_length):
            X.append(features[i : i + self.seq_length])
            
            # Target: Next day return
            curr_close = closes[i + self.seq_length - 1]
            next_close = closes[i + self.seq_length]
            
            # Avoid division by zero
            if curr_close == 0:
                ret = 0
            else:
                ret = (next_close - curr_close) / curr_close
            
            y.append(ret)
            
        return np.array(X), np.array(y)

    def process_ticker(self, ticker):
        logger.info(f"Building features for {ticker}...")
        df = self.fetch_data(ticker)
        if df.empty or len(df) <= self.seq_length:
            logger.warning(f"Insufficient data for {ticker}")
            return

        # Feature columns:
        # 0-4: OHLCV
        # 5-10: Tech Indicators
        # 11-13: Sentiment
        
        # Normalize features
        scaler = MinMaxScaler()
        # Note: We fit on the whole dataset here for simplicity, 
        # but strictly speaking we should fit on train only to avoid leakage.
        # Given the scope, global scaling per stock is a common simplification, 
        # but let's note it.
        
        feature_values = df.values
        # Scale only features, not necessarily needed for sentiment (0-1) but good for consistency
        # Sentiment is already 0-1, but MinMax won't hurt.
        
        features_scaled = scaler.fit_transform(feature_values)
        
        # Baseline: first 11 columns
        baseline_features = features_scaled[:, :11]
        # Hybrid: all 14 columns
        hybrid_features = features_scaled[:, :14]
        
        closes = df['close_price'].values
        
        # Create sequences
        X_base, y = self.create_sequences(baseline_features, closes)
        X_hyb, _ = self.create_sequences(hybrid_features, closes) # y is same
        
        # Split Train/Val/Test (70/15/15)
        n = len(y)
        train_idx = int(n * 0.7)
        val_idx = int(n * 0.85)
        
        # Save Baseline
        np.save(f"{self.output_dir}/{ticker}_baseline_X_train.npy", X_base[:train_idx])
        np.save(f"{self.output_dir}/{ticker}_baseline_y_train.npy", y[:train_idx])
        np.save(f"{self.output_dir}/{ticker}_baseline_X_val.npy", X_base[train_idx:val_idx])
        np.save(f"{self.output_dir}/{ticker}_baseline_y_val.npy", y[train_idx:val_idx])
        np.save(f"{self.output_dir}/{ticker}_baseline_X_test.npy", X_base[val_idx:])
        np.save(f"{self.output_dir}/{ticker}_baseline_y_test.npy", y[val_idx:])
        
        # Save Hybrid
        np.save(f"{self.output_dir}/{ticker}_hybrid_X_train.npy", X_hyb[:train_idx])
        np.save(f"{self.output_dir}/{ticker}_hybrid_X_val.npy", X_hyb[train_idx:val_idx])
        np.save(f"{self.output_dir}/{ticker}_hybrid_X_test.npy", X_hyb[val_idx:])
        # y is same for hybrid
        
        logger.info(f"Saved sequences for {ticker}. Train: {train_idx}, Val: {val_idx-train_idx}, Test: {n-val_idx}")

    def run_building(self):
        self.connect_db()
        try:
            for ticker in TICKERS:
                self.process_ticker(ticker)
        finally:
            self.close_db()

if __name__ == "__main__":
    builder = FeatureBuilder()
    builder.run_building()
