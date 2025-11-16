import requests
import pandas as pd
from globals import ALPHA_VANTAGE_API_KEY, TICKERS

class LLM:

    SENTIMENT_ARTICLES_PER_TICKER = 50

    def feature_vector(self):
        return [self.get_sentiment(ticker) for ticker in TICKERS]

    def get_sentiment(self, ticker: str):
        data = self.get_data(ticker)
        articles = data["feed"]

        ticker_sentiments = [
            next(filter(
                lambda t: t["ticker"] == ticker,
                article["ticker_sentiment"]
            )) for article in articles
        ]

        total_relevance = sum(sentiment["relevance_score"] for sentiment in ticker_sentiments)

        average_sentiment = sum(
            sentiment["ticker_sentiment_score"] * sentiment["relevance_score"]
            for sentiment in ticker_sentiments
        ) / total_relevance

        return average_sentiment
    

    def get_data(self, ticker: str):
        return requests.get(
            f"https://www.alphavantage.co/query"
            f"?function=NEWS_SENTIMENT"
            f"&tickers={ticker}"
            f"&limit={self.SENTIMENT_ARTICLES_PER_TICKER}"
            f"&api_key={ALPHA_VANTAGE_API_KEY}"
        ).json()





            


        
        


    