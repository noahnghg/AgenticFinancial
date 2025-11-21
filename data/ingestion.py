import requests
import os
from dotenv import load_dotenv
import pandas as pd
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

# Get the API key from environment variables
API_KEY = os.getenv("VANTAGE_API_KEY")
BASE_URL = "https://www.alphavantage.co/query"

def fetch_stock_data(symbol="AAPL", function="TIME_SERIES_DAILY", outputsize="compact"):
    params = {
        "function": function,
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": API_KEY,
    }
    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()
    return response.json()

def fetch_news_data(function='NEWS_SENTIMENT'):
    params = {
        "function": function,
        "apikey": API_KEY
    }
    response = requests.get(BASE_URL, params=params)
    response.raise_for_status() 
    return response.json()

def export_stock_data_to_csv(symbol="AAPL", function="TIME_SERIES_DAILY", outputsize="compact", filename=None):
    """
    Fetch stock data and export to CSV file
    
    Args:
        symbol: Stock symbol (e.g., 'AAPL', 'GOOGL')
        function: API function to use
        outputsize: 'compact' (last 100 data points) or 'full' (20+ years)
        filename: Optional custom filename. If None, auto-generates based on symbol and date
    
    Returns:
        str: Path to the created CSV file
    """
    # Fetch the data
    data = fetch_stock_data(symbol, function, outputsize)
    
    # Extract time series data
    time_series_key = [key for key in data.keys() if 'Time Series' in key][0]
    time_series = data[time_series_key]
    
    # Convert to DataFrame
    df = pd.DataFrame.from_dict(time_series, orient='index')
    df.index.name = 'date'
    df.reset_index(inplace=True)
    
    # Clean column names (remove numbers like '1. open' -> 'open')
    df.columns = [col.split('. ')[1] if '. ' in col else col for col in df.columns]
    
    # Convert numeric columns to float
    numeric_cols = [col for col in df.columns if col != 'date']
    df[numeric_cols] = df[numeric_cols].astype(float)
    
    # Generate filename if not provided
    if filename is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{symbol}_stock_data_{timestamp}.csv"
    
    # Export to CSV
    df.to_csv(filename, index=False)
    print(f"Stock data exported to: {filename}")
    return filename

def export_news_data_to_csv(function='NEWS_SENTIMENT', filename=None):
    """
    Fetch news sentiment data and export to CSV file
    
    Args:
        function: API function to use
        filename: Optional custom filename. If None, auto-generates based on date
    
    Returns:
        str: Path to the created CSV file
    """
    # Fetch the data
    data = fetch_news_data(function)
    
    # Extract feed (news articles)
    feed = data.get('feed', [])
    
    # Convert to DataFrame
    df = pd.DataFrame(feed)
    
    # Flatten ticker sentiment data if present
    if 'ticker_sentiment' in df.columns:
        # Create separate columns for main ticker sentiments
        df['main_ticker'] = df['ticker_sentiment'].apply(
            lambda x: x[0]['ticker'] if x and len(x) > 0 else None
        )
        df['main_ticker_sentiment_score'] = df['ticker_sentiment'].apply(
            lambda x: float(x[0]['ticker_sentiment_score']) if x and len(x) > 0 else None
        )
        df['main_ticker_relevance_score'] = df['ticker_sentiment'].apply(
            lambda x: float(x[0]['relevance_score']) if x and len(x) > 0 else None
        )
    
    # Generate filename if not provided
    if filename is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"news_sentiment_{timestamp}.csv"
    
    # Export to CSV
    df.to_csv(filename, index=False)
    print(f"News data exported to: {filename}")
    return filename

# Example usage:
if __name__ == "__main__":
    # Export stock data for Apple
    export_stock_data_to_csv(symbol="AAPL", outputsize="compact")
    
    # Export news sentiment data
    export_news_data_to_csv()