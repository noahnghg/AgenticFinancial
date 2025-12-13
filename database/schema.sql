-- Stocks metadata
CREATE TABLE IF NOT EXISTS stocks (
    ticker VARCHAR(10) PRIMARY KEY,
    name VARCHAR(255),
    sector VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Historical Price Data (OHLCV)
CREATE TABLE IF NOT EXISTS price_data (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker),
    market_date DATE NOT NULL,
    open_price DECIMAL(12, 4),
    high_price DECIMAL(12, 4),
    low_price DECIMAL(12, 4),
    close_price DECIMAL(12, 4),
    volume BIGINT,
    UNIQUE(ticker, market_date)
);

-- Daily Sentiment Data
CREATE TABLE IF NOT EXISTS sentiment_data (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker),
    market_date DATE NOT NULL,
    bullish_score DECIMAL(5, 4),
    neutral_score DECIMAL(5, 4),
    bearish_score DECIMAL(5, 4),
    news_volume INTEGER,
    UNIQUE(ticker, market_date)
);

-- Technical Indicators (Computed)
CREATE TABLE IF NOT EXISTS technical_indicators (
    id SERIAL PRIMARY KEY,
    ticker VARCHAR(10) REFERENCES stocks(ticker),
    market_date DATE NOT NULL,
    sma_20 DECIMAL(12, 4),
    sma_50 DECIMAL(12, 4),
    rsi_14 DECIMAL(12, 4),
    macd DECIMAL(12, 4),
    bb_high DECIMAL(12, 4),
    bb_low DECIMAL(12, 4),
    UNIQUE(ticker, market_date)
);

-- Model Predictions
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    model_type VARCHAR(50), -- 'baseline' or 'hybrid'
    ticker VARCHAR(10) REFERENCES stocks(ticker),
    prediction_date DATE NOT NULL,
    predicted_return DECIMAL(12, 6),
    actual_return DECIMAL(12, 6),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
