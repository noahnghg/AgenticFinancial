# Stock Sentiment Prediction - LSTM Comparison Study

## Project Overview
This project investigates whether incorporating daily market sentiment (bullish, neutral, bearish) improves stock price prediction compared to using only historical price data. We implement two LSTM models—a baseline model using price data alone and a hybrid model adding sentiment features—to empirically determine if sentiment provides measurable predictive value.

## Research Question
**Does daily market sentiment improve short-term stock price prediction accuracy?**

We test this through controlled comparison:
- **Baseline Model**: LSTM trained on OHLCV + technical indicators (11 features)
- **Hybrid Model**: LSTM trained on OHLCV + technical indicators + sentiment (14 features)
- **Evaluation**: Compare performance using MSE, MDA, and F1 score

---

## Functional Requirements

### Data Collection & Preparation
- Fetch historical price data (OHLCV) from AlphaVantage API
- Fetch sentiment data (bullish/neutral/bearish scores) from AlphaVantage API
- Store data in PostgreSQL database with normalized schema
- Calculate technical indicators (SMA-20, SMA-50, RSI-14, MACD, Bollinger Bands, Volume-MA)
- Normalize all features (Min-Max scaling per stock)
- Create 60-day sequences for LSTM input

### Model Development
- Build baseline LSTM model (accepts 11 features per timestep)
- Build hybrid LSTM model (accepts 14 features per timestep)
- Maintain identical architecture between models (only input size differs)
- Train both models with early stopping

### Evaluation
- Calculate prediction metrics: MSE, MDA, F1 score
- Perform statistical significance testing (paired t-test)
- Generate comparison visualizations
- Determine if sentiment improves prediction

---

## Tech Stack

### Core Technologies
- **Database**: PostgreSQL 14+ (normalized schema for financial time-series data)
- **Deep Learning**: PyTorch 2.0+ (LSTM implementation)
- **Data Processing**: NumPy, Pandas
- **API**: AlphaVantage (unified source for price + sentiment)
- **Technical Indicators**: ta (Technical Analysis library)
- **Evaluation**: scikit-learn (metrics), scipy (statistical tests)

### Visualization & Development
- Matplotlib, Seaborn (result plotting)
- Jupyter Notebook (exploratory analysis)
- Git/GitHub (version control)

### Optional
- MLFlow (model versioning and experiment tracking)

---

## Model Architecture

### Baseline LSTM
- **Input**: (batch_size, 60, 11)
  - 60-day sequences
  - 11 features: OHLCV (5) + Technical indicators (6)
- **Architecture**: 2-layer LSTM, 128 hidden units, dropout 0.2
- **Output**: (batch_size, 1) - Predicted next-day return

### Hybrid LSTM
- **Input**: (batch_size, 60, 14)
  - 60-day sequences
  - 14 features: OHLCV (5) + Technical indicators (6) + Sentiment (3)
- **Architecture**: IDENTICAL to baseline (2-layer LSTM, 128 hidden units, dropout 0.2)
- **Output**: (batch_size, 1) - Predicted next-day return

**Key Design Choice**: Identical architectures ensure any performance difference is attributable solely to sentiment features.

---

## Adjustable Hyperparameters

### Model Architecture
- Hidden size (default: 128)
- Number of LSTM layers (default: 2)
- Dropout rate (default: 0.2)
- Fully connected layer sizes (default: 128 → 64 → 1)

### Training Configuration
- Learning rate (default: 0.001)
- Batch size (default: 32)
- Max epochs (default: 100)
- Early stopping patience (default: 10)

### Data Configuration
- Sequence length (default: 60 days)
- Number of stocks (default: 5 - NVDA, AAPL, META, AMZN, MSFT)
- Train/val/test split (default: 70/15/15)

### Evaluation Metrics
- Primary: MSE (Mean Squared Error)
- Secondary: MDA (Movement Direction Accuracy), F1 Score
- Statistical significance threshold: α = 0.05

---

## Database Schema

### PostgreSQL Tables
```sql
stocks                    -- Stock metadata (ticker, name, sector)
price_data                -- Historical OHLCV data
technical_indicators      -- Computed technical features
sentiment_data            -- Daily sentiment scores (bullish, neutral, bearish)
predictions               -- Model outputs for evaluation
```

See `database/schema.sql` for complete table definitions.

---

## Folder Structure
```
project/
├── database/
│   ├── schema.sql              # PostgreSQL table definitions
│   ├── init_db.py              # Database setup script
│   └── seed_data.sql           # Initial stock metadata
│
├── data/
│   ├── sequences/              # Processed sequences ready for training
│   │   ├── {STOCK}_baseline_X_train.npy
│   │   ├── {STOCK}_baseline_y_train.npy
│   │   ├── {STOCK}_hybrid_X_train.npy
│   │   └── ... (train/val/test splits)
│   └── metadata/               # Configuration files
│
├── src/
│   ├── data_pipeline/
│   │   ├── fetcher.py          # AlphaVantage API calls
│   │   ├── cleaner.py          # Data normalization & technical indicators
│   │   └── feature_builder.py # Sequence creation
│   │
│   ├── models/
│   │   ├── lstm_baseline.py    # Baseline LSTM (11 features)
│   │   ├── lstm_hybrid.py      # Hybrid LSTM (14 features)
│   │   └── data_loader.py      # PyTorch Dataset & DataLoader
│   │
│   ├── training/
│   │   ├── trainer.py          # Training loop with early stopping
│   │   └── evaluator.py        # Metrics calculation & comparison
│   │
│   └── utils/
│       ├── logger.py           # Logging setup
│       └── metrics.py          # MSE, MDA, F1 implementations
│
├── outputs/
│   ├── models/                 # Saved model checkpoints (.pth files)
│   ├── logs/                   # Training logs
│   └── results/                # Evaluation results & visualizations
│
├── notebooks/                  # Exploratory analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_testing.ipynb
│   └── 03_results_analysis.ipynb
│
├── scripts/
│   ├── setup_database.sh       # One-time database initialization
│   ├── fetch_all_data.py       # Data collection script
│   └── train_models.py         # Main training orchestration
│
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Data Format

### Input Sequences
```python
# Baseline sequences
X_baseline.shape = (num_samples, 60, 11)
y_baseline.shape = (num_samples, 1)

# Hybrid sequences
X_hybrid.shape = (num_samples, 60, 14)
y_hybrid.shape = (num_samples, 1)
```

### Feature Breakdown
**Baseline (11 features per day):**
1. Open price (normalized)
2. High price (normalized)
3. Low price (normalized)
4. Close price (normalized)
5. Volume (normalized)
6. SMA-20
7. SMA-50
8. RSI-14
9. MACD
10. Bollinger Band High
11. Bollinger Band Low

**Hybrid (14 features per day):**
- All 11 baseline features +
12. Bullish sentiment score (0-1)
13. Neutral sentiment score (0-1)
14. Bearish sentiment score (0-1)

---

