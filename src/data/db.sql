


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

CREATE TABLE news_articles (
    article_id SERIAL PRIMARY KEY,
    url TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    summary TEXT,
    published_date DATE NOT NULL,
    source_domain VARCHAR(255)
);

CREATE TABLE article_sentiment (
    id SERIAL PRIMARY KEY,
    article_id BIGINT REFERENCES news_articles(article_id) ON DELETE CASCADE,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    sentiment_score DECIMAL(5, 4) NOT NULL,
    relevance_score DECIMAL(5, 4) NOT NULL,
    
    CONSTRAINT unique_article_ticker UNIQUE (article_id, ticker)
);

CREATE TABLE daily_sentiment (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    market_date DATE NOT NULL,
    bullish_score DECIMAL(6, 5) NOT NULL,
    neutral_score DECIMAL(6, 5) NOT NULL,
    bearish_score DECIMAL(6, 5) NOT NULL,
    news_volume INT NOT NULL,
    
    CONSTRAINT unique_stock_date_sentiment UNIQUE (ticker, market_date),
    CONSTRAINT sentiment_scores_sum_check CHECK (
        ABS(bullish_score + neutral_score + bearish_score - 1.0) < 0.001
    )
);

CREATE TABLE technical_indicators (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    market_date DATE NOT NULL,
    sma_20 DECIMAL(12, 4),
    sma_50 DECIMAL(12, 4),
    rsi_14 DECIMAL(6, 3),
    macd DECIMAL(12, 6),
    bb_high DECIMAL(12, 4),
    bb_low DECIMAL(12, 4),
    volume_ma BIGINT,
    
    CONSTRAINT unique_stock_date_indicators UNIQUE (ticker, market_date)
);

CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker) ON DELETE CASCADE,
    market_date DATE NOT NULL,
    model_type VARCHAR(50) NOT NULL,
    predicted_return DECIMAL(10, 6),
    actual_return DECIMAL(10, 6),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    CONSTRAINT unique_prediction UNIQUE (ticker, market_date, model_type)
);

CREATE INDEX idx_prices_ticker_date ON daily_prices(ticker, market_date);
CREATE INDEX idx_news_articles_published ON news_articles(published_at);
CREATE INDEX idx_news_articles_source ON news_articles(source_domain);
CREATE INDEX idx_article_sentiment_ticker ON article_sentiment(ticker);
CREATE INDEX idx_article_sentiment_article ON article_sentiment(article_id);
CREATE INDEX idx_sentiment_ticker_date ON daily_sentiment(ticker, market_date);
CREATE INDEX idx_indicators_ticker_date ON technical_indicators(ticker, market_date);
CREATE INDEX idx_predictions_ticker_date ON predictions(ticker, market_date);
CREATE INDEX idx_predictions_model_type ON predictions(model_type);

INSERT INTO stocks (ticker, company_name, sector, volatility_profile) VALUES
('NVDA', 'NVIDIA Corp', 'AI/Technology', 'High'),
('AAPL', 'Apple Inc', 'Consumer Electronics', 'Moderate'),
('META', 'Meta Platforms', 'Social Media', 'High'),
('AMZN', 'Amazon.com Inc', 'E-commerce', 'Moderate-High'),
('MSFT', 'Microsoft Corp', 'Software', 'Moderate');