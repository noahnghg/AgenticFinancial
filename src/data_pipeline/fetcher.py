import os
import time
import requests
import psycopg2
from psycopg2.extras import execute_values
from datetime import datetime
from src.globals import ALPHA_VANTAGE_API_KEY, SENTIMENT_RELEVANCE_EXPONENT, TICKERS
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class DataFetcher:
    def __init__(self, db_config=None):
        self.api_key = ALPHA_VANTAGE_API_KEY
        self.base_url = "https://www.alphavantage.co/query"
        # Default to local config if not provided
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

    def fetch_price_data(self, ticker):
        """Fetches Daily OHLCV data."""
        logger.info(f"Fetching Price Data for {ticker}...")
        params = {
            "function": "TIME_SERIES_DAILY",
            "symbol": ticker,
            "outputsize": "full",
            "apikey": self.api_key
        }
        try:
            response = requests.get(self.base_url, params=params)
            data = response.json()
            
            if "Time Series (Daily)" not in data:
                logger.warning(f"Error fetching prices for {ticker}: {data.get('Note', 'Unknown Error')}")
                return []

            results = []
            for date_str, values in data["Time Series (Daily)"].items():
                results.append((
                    ticker,
                    date_str,
                    float(values['1. open']),
                    float(values['2. high']),
                    float(values['3. low']),
                    float(values['4. close']),
                    int(values['5. volume'])
                ))
            return results
        except Exception as e:
            logger.error(f"Exception fetching price data for {ticker}: {e}")
            return []

    def calculate_sentiments(self, sentiment_weight_pairs):
        """
        Calculate bullish, neutral, and bearish scores.
        """
        bullish_mass = 0
        neutral_mass = 0
        bearish_mass = 0
        
        for sentiment, weight in sentiment_weight_pairs:        
            bullish_mass += max(0, sentiment) * weight
            neutral_mass += (1 - abs(sentiment)) * weight
            bearish_mass += max(0, -sentiment) * weight
        
        total = bullish_mass + neutral_mass + bearish_mass
        if total == 0:
            return 0, 1, 0 # Default to neutral if no mass
        
        return (
            bullish_mass / total,
            neutral_mass / total,
            bearish_mass / total
        )

    def fetch_sentiment_data(self, ticker):
        """Fetches News Sentiment."""
        logger.info(f"Fetching Sentiment Data for {ticker}...")
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "limit": 1000,
            "apikey": self.api_key
        }
        try:
            response = requests.get(self.base_url, params=params)
            data = response.json()

            if "feed" not in data:
                logger.warning(f"Error fetching sentiment for {ticker}: {data.get('Note', 'Unknown Error')}")
                return []

            daily_sentiments = {}
            for article in data['feed']:
                date_str = article['time_published'][:8]
                fmt_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

                # Find sentiment for this specific ticker
                sentiment_info = next((t for t in article["ticker_sentiment"] if t["ticker"] == ticker), None)
                
                if sentiment_info:
                    sentiment = float(sentiment_info["ticker_sentiment_score"])
                    weight = float(sentiment_info["relevance_score"]) ** SENTIMENT_RELEVANCE_EXPONENT
                    
                    if fmt_date not in daily_sentiments:
                        daily_sentiments[fmt_date] = []
                    daily_sentiments[fmt_date].append((sentiment, weight))

            results = []
            for date_key, sentiments in daily_sentiments.items():
                bullish, neutral, bearish = self.calculate_sentiments(sentiments)
                results.append((
                    ticker,
                    date_key,
                    bullish,
                    neutral,
                    bearish,
                    len(sentiments)
                ))
            return results
        except Exception as e:
            logger.error(f"Exception fetching sentiment data for {ticker}: {e}")
            return []

    def save_prices(self, prices):
        if not prices:
            return
        query = """
            INSERT INTO price_data (ticker, market_date, open_price, high_price, low_price, close_price, volume)
            VALUES %s
            ON CONFLICT (ticker, market_date) DO NOTHING;
        """
        try:
            with self.conn.cursor() as cursor:
                execute_values(cursor, query, prices)
                self.conn.commit()
                logger.info(f"Saved {len(prices)} price records.")
        except Exception as e:
            logger.error(f"Error saving prices: {e}")
            self.conn.rollback()

    def save_sentiments(self, sentiments):
        if not sentiments:
            return
        query = """
            INSERT INTO sentiment_data (ticker, market_date, bullish_score, neutral_score, bearish_score, news_volume)
            VALUES %s
            ON CONFLICT (ticker, market_date) DO NOTHING;
        """
        try:
            with self.conn.cursor() as cursor:
                execute_values(cursor, query, sentiments)
                self.conn.commit()
                logger.info(f"Saved {len(sentiments)} sentiment records.")
        except Exception as e:
            logger.error(f"Error saving sentiments: {e}")
            self.conn.rollback()

    def run_ingestion(self):
        self.connect_db()
        try:
            for ticker in TICKERS:
                # Prices
                prices = self.fetch_price_data(ticker)
                self.save_prices(prices)
                time.sleep(12) # Rate limit

                # Sentiment
                sentiments = self.fetch_sentiment_data(ticker)
                self.save_sentiments(sentiments)
                time.sleep(12) # Rate limit
        finally:
            self.close_db()

if __name__ == "__main__":
    fetcher = DataFetcher()
    fetcher.run_ingestion()
