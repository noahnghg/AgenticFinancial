import os
import time
import requests
import psycopg2
from psycopg2.extras import execute_values
from globals import ALPHA_VANTAGE_API_KEY, SENTIMENT_RELEVANCE_EXPONENT, TICKERS
from datetime import datetime
import statistics
from dotenv import load_dotenv

# --- CONFIGURATION ---
# Replace with your actual credentials
DB_HOST = "localhost"
DB_NAME = "stock_prediction_db"
DB_USER = "postgres"
DB_PASS = "password"

def get_db_connection():
    conn = psycopg2.connect(
        host=DB_HOST,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASS
    )
    return conn

def fetch_price_data(ticker):
    """Fetches Daily OHLCV data."""
    print(f"Fetching Price Data for {ticker}...")
    url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={ticker}&outputsize=full&apikey={ALPHA_VANTAGE_API_KEY}'
    response = requests.get(url)
    data = response.json()
    
    if "Time Series (Daily)" not in data:
        print(f"Error fetching prices for {ticker}: {data.get('Note', 'Unknown Error')}")
        return []

    results = []
    # Process the dictionary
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

def fetch_sentiment_data(ticker):
    """
    Fetches News Sentiment.
    AlphaVantage returns a list of news articles. We must group them by day
    and calculate an average sentiment score for that day.
    """
    print(f"Fetching Sentiment Data for {ticker}...")
    # 'limit=1000' is the max for news. Note: Free tier might limit how far back you can go.
    url = f'https://www.alphavantage.co/query?function=NEWS_SENTIMENT&tickers={ticker}&limit=1000&apikey={ALPHA_VANTAGE_API_KEY}'
    response = requests.get(url)
    data = response.json()

    if "feed" not in data:
        print(f"Error fetching sentiment for {ticker}: {data.get('Note', 'Unknown Error')}")
        return []

    # Aggregation Logic
    daily_sentiments = {} # Key: Date, Value: List of (sentiment, relevance) tuples

    for article in data['feed']:
        # Parse date (Format: 20230412T132500)
        date_str = article['time_published'][:8]
        fmt_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

        sentiment_info = next(filter(
            lambda t: t["ticker"] == ticker,
            article["ticker_sentiment"]
        ))

        sentiment = float(sentiment_info["ticker_sentiment_score"])
        relevance = float(sentiment_info["relevance_score"]) ** SENTIMENT_RELEVANCE_EXPONENT
        
        if fmt_date not in daily_sentiments:
            daily_sentiments[fmt_date] = []
        daily_sentiments[fmt_date].append((sentiment, relevance))

    # Prepare tuples for DB
    results = []
    for date_key, sentiments in daily_sentiments.items():
        total_relevance = sum(sent[1] for sent in sentiments)
        avg_sentiment = sum(sent[0] * sent[1] for sent in sentiments) / total_relevance
        
        # Simple labeling logic based on score
        label = "Neutral"
        if avg_sentiment > 0.15: label = "Bullish"
        elif avg_sentiment < -0.15: label = "Bearish"
        
        results.append((
            ticker,
            date_key,
            avg_sentiment,
            label,
            len(sentiments) # news_volume
        ))
    
    return results

def seed_database():
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        for ticker in TICKERS:
            # 1. Price Data
            prices = fetch_price_data(ticker)
            if prices:
                insert_query = """
                    INSERT INTO daily_prices (ticker, market_date, open_price, high_price, low_price, close_price, volume)
                    VALUES %s
                    ON CONFLICT (ticker, market_date) DO NOTHING;
                """
                execute_values(cursor, insert_query, prices)
                print(f"Inserted {len(prices)} price records for {ticker}.")
            
            # API Rate Limit Sleep (Free tier is strict!)
            # 5 calls per minute = 1 call every 12 seconds. 
            time.sleep(15) 

            # 2. Sentiment Data
            sentiments = fetch_sentiment_data(ticker)
            if sentiments:
                insert_query = """
                    INSERT INTO daily_sentiment (ticker, market_date, avg_sentiment_score, sentiment_label, news_volume)
                    VALUES %s
                    ON CONFLICT (ticker, market_date) DO NOTHING;
                """
                execute_values(cursor, insert_query, sentiments)
                print(f"Inserted {len(sentiments)} sentiment records for {ticker}.")

            conn.commit()
            print(f"--- Completed {ticker} ---")
            
            # Sleep again before next stock
            time.sleep(15)

    except Exception as e:
        print(f"An error occurred: {e}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()
        print("Database connection closed.")

if __name__ == "__main__":
    seed_database()