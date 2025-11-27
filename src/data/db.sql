


CREATE TABLE stocks (
    ticker VARCHAR(10) PRIMARY KEY,
    company_name VARCHAR(100) NOT NULL,
    sector VARCHAR(50),
    volatility_profile VARCHAR(20)
);

CREATE TABLE daily_prices (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    market_date DATE NOT NULL,
    open_price DECIMAL(12, 4) NOT NULL,
    high_price DECIMAL(12, 4) NOT NULL,
    low_price DECIMAL(12, 4) NOT NULL,
    close_price DECIMAL(12, 4) NOT NULL,
    volume BIGINT NOT NULL,
    
    CONSTRAINT unique_stock_date_price UNIQUE (ticker, market_date)
);

CREATE TABLE daily_sentiment (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    market_date DATE NOT NULL,
    avg_sentiment_score DECIMAL(5, 4),
    sentiment_label VARCHAR(20),
    news_volume INT,
    
    CONSTRAINT unique_stock_date_sentiment UNIQUE (ticker, market_date)
);

CREATE INDEX idx_prices_ticker_date ON daily_prices(ticker, market_date);
CREATE INDEX idx_sentiment_ticker_date ON daily_sentiment(ticker, market_date);

INSERT INTO stocks (ticker, company_name, sector, volatility_profile) VALUES
('NVDA', 'NVIDIA Corp', 'AI/Technology', 'High'),
('AAPL', 'Apple Inc', 'Consumer Electronics', 'Moderate'),
('META', 'Meta Platforms', 'Social Media', 'High'),
('AMZN', 'Amazon.com Inc', 'E-commerce', 'Moderate-High'),
('MSFT', 'Microsoft Corp', 'Software', 'Moderate');