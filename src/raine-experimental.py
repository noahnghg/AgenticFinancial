
import requests
from globals import ALPHA_VANTAGE_API_KEY, TICKERS
import matplotlib.pyplot as plt
from collections import Counter
import pandas as pd

for ticker in TICKERS:
    url = (
        f'https://www.alphavantage.co/query'
        F'?function=NEWS_SENTIMENT'
        f'&tickers={ticker}'
        f'&limit=1000'
        f'&apikey={ALPHA_VANTAGE_API_KEY}'
    )

    response = requests.get(url)
    data = response.json()

    # Gather all publication dates
    dates = []
    for article in data['feed']:
        date_str = article['time_published'][:8]
        fmt_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        dates.append(fmt_date)

    # Count articles per day
    date_counts = Counter(dates)

    # Build a DataFrame sorted by date
    df = pd.DataFrame(
        sorted(date_counts.items()), columns=["date", "num_articles"]
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Calculate cumulative sum
    df["cumulative_articles"] = df["num_articles"].cumsum()

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], df["cumulative_articles"], marker='o')
    plt.title(f"Cumulative Article Count Over Time for {ticker}")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Number of Articles")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

