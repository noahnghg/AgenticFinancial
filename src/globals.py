import os
from dotenv import load_dotenv

load_dotenv()

ALPHA_VANTAGE_API_KEY = os.getenv("VANTAGE_API_KEY")
TICKERS = ["NVDA", "AAPL", "META", "AMZN", "MSFT"]
TICKERS_STR = ",".join(TICKERS)

# parameter tuning
SENTIMENT_RELEVANCE_EXPONENT = 1.0  # higher exponent means more weight given to highly relevant articles (should be between 1 and 2)
