import os
from dotenv import load_dotenv

load_dotenv()

# Environment variables
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")


# Constants
TICKERS = ["AAPL", "MSFT", "GOOG", "IBM"]

