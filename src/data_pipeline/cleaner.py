import pandas as pd
import ta
import psycopg2
from psycopg2.extras import execute_values
from src.globals import TICKERS
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class DataCleaner:
    def __init__(self, db_config=None):
        self.db_config = db_config or {
            "host": "localhost",
            "database": "stock_prediction_db",
            "user": "postgres",
            "password": "password"
        }
        self.conn = None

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
            logger.info("Database connection closed.")

    def fetch_raw_prices(self, ticker):
        query = """
            SELECT market_date, open_price, high_price, low_price, close_price, volume
            FROM price_data
            WHERE ticker = %s
            ORDER BY market_date ASC
        """
        try:
            df = pd.read_sql(query, self.conn, params=(ticker,))
            if not df.empty:
                df['market_date'] = pd.to_datetime(df['market_date'])
                df.set_index('market_date', inplace=True)
            return df
        except Exception as e:
            logger.error(f"Error fetching prices for {ticker}: {e}")
            return pd.DataFrame()

    def compute_indicators(self, df):
        if df.empty:
            return df
            
        # Ensure data is sorted
        df = df.sort_index()
        
        try:
            # SMA
            df['sma_20'] = ta.trend.sma_indicator(df['close_price'], window=20)
            df['sma_50'] = ta.trend.sma_indicator(df['close_price'], window=50)
            
            # RSI
            df['rsi_14'] = ta.momentum.rsi(df['close_price'], window=14)
            
            # MACD
            df['macd'] = ta.trend.macd(df['close_price'])
            
            # Bollinger Bands
            indicator_bb = ta.volatility.BollingerBands(close=df['close_price'], window=20, window_dev=2)
            df['bb_high'] = indicator_bb.bollinger_hband()
            df['bb_low'] = indicator_bb.bollinger_lband()
            
            # Drop NaN values created by windows
            return df.dropna()
        except Exception as e:
            logger.error(f"Error computing indicators: {e}")
            return pd.DataFrame()

    def save_indicators(self, ticker, df):
        if df.empty:
            return

        query = """
            INSERT INTO technical_indicators (ticker, market_date, sma_20, sma_50, rsi_14, macd, bb_high, bb_low)
            VALUES %s
            ON CONFLICT (ticker, market_date) DO NOTHING;
        """
        data = []
        for date, row in df.iterrows():
            data.append((
                ticker,
                date.date(),
                row['sma_20'],
                row['sma_50'],
                row['rsi_14'],
                row['macd'],
                row['bb_high'],
                row['bb_low']
            ))
            
        try:
            with self.conn.cursor() as cursor:
                execute_values(cursor, query, data)
                self.conn.commit()
                logger.info(f"Saved {len(data)} indicators for {ticker}")
        except Exception as e:
            logger.error(f"Error saving indicators for {ticker}: {e}")
            self.conn.rollback()

    def process_ticker(self, ticker):
        logger.info(f"Processing indicators for {ticker}...")
        df = self.fetch_raw_prices(ticker)
        if df.empty:
            logger.warning(f"No price data found for {ticker}")
            return
        
        df_indicators = self.compute_indicators(df)
        self.save_indicators(ticker, df_indicators)

    def run_cleaning(self):
        self.connect_db()
        try:
            for ticker in TICKERS:
                self.process_ticker(ticker)
        finally:
            self.close_db()

if __name__ == "__main__":
    cleaner = DataCleaner()
    cleaner.run_cleaning()
