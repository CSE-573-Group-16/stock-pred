# Stock Prediction Pipeline

A time-aware machine learning pipeline for predicting stock price movements using technical indicators and news sentiment analysis. Built for AMZN/AAPL 2018 data.

## Features

- **Data Loading**: Load and standardize chart (CSV) and news (JSON) data with timezone handling
- **Feature Engineering**: 
  - Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, etc.)
  - News sentiment analysis (VADER, finance lexicon)
  - Time-decayed news aggregation to bar level
- **Model Training**: Train and compare baseline models (Logistic Regression, Linear SVM, XGBoost)
- **Backtesting**: Evaluate trading strategies with long/flat policy
- **Interactive Dashboard**: Streamlit-based UI for all operations

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. The VADER lexicon will be automatically downloaded on first use.

## Project Structure

```
project root/
  CHARTS/                  # Chart CSV files (AMAZON*.csv, APPLE*.csv)
  NEWS/                    # News JSON files (news_*.json)
  conf/
    config.yaml           # Configuration file
  src/
    io/                   # Data loaders
      loaders.py          # Load charts and news
      calendar.py         # Trading calendar helpers
    features/             # Feature engineering
      technical.py        # Technical indicators
      text_lexicon.py     # Sentiment analysis
      aggregate.py        # News aggregation
    labeling/
      labels.py           # Label generation
    modeling/
      baselines.py        # Model training
    eval/
      metrics.py          # Evaluation metrics
      backtest.py         # Backtesting engine
    utils/
      time.py             # Time utilities
      common.py           # Common utilities
  app/                    # Streamlit pages
    Home.py               # Landing page
    1_Data_Preview.py     # Data exploration
    2_Feature_Builder.py  # Feature engineering
    3_Train_Compare.py    # Model training
    4_Backtest_Dashboard.py # Backtesting
    5_Inference_Playback.py # Inference visualization
  models/saved/           # Saved models
  reports/figs/           # Generated figures
```

## Usage

### Running the Streamlit App

```bash
streamlit run Home.py
```

Or:

```bash
streamlit run main.py
```

The app will open in your browser. Streamlit will automatically discover pages in the `pages/` directory and add them to the sidebar navigation. Navigate through the pages using the sidebar:

1. **Home**: Landing page with overview
2. **Data Preview**: Explore loaded data
3. **Feature Builder**: Build features for selected ticker/horizon
4. **Train & Compare**: Train models and compare performance
5. **Backtest Dashboard**: Evaluate trading strategies
6. **Inference Playback**: Visualize predictions over time

### Data Schemas

#### Charts CSV Format

Expected columns (no header):
- `Date`: Format `YYYY.MM.DD` (e.g., `2017.11.09`)
- `Time`: Format `HH:MM` (e.g., `18:50`)
- `Open`, `High`, `Low`, `Close`, `Volume`: Numeric values

File naming convention:
- `AMAZON5.csv` → AMZN 5-minute bars
- `AMAZON15.csv` → AMZN 15-minute bars
- `AMAZON30.csv` → AMZN 30-minute bars
- `AMAZON60.csv` → AMZN 1-hour bars
- `AMAZON240.csv` → AMZN 4-hour bars
- `AMAZON1440.csv` → AMZN 1-day bars
- Same pattern for `APPLE*.csv` → AAPL

#### News JSON Format

Each file contains either a single article object or an array of objects with:
- `published`: ISO timestamp with timezone (e.g., `"2018-01-03T22:33:00.000+02:00"`)
- `title`: Article title
- `text` or `body` or `content`: Article body
- `url`: Article URL
- `thread.site_full`: Source website

### Ticker Inference

News articles are automatically tagged with tickers using keyword matching:

**AAPL keywords**: AAPL, Apple, iPhone, Mac, Cupertino, Tim Cook, Apple Inc.

**AMZN keywords**: AMZN, Amazon, Bezos, Prime, AWS, Amazon.com

Articles matching both sets are tagged with both tickers. Articles matching neither are dropped.

### Feature Engineering

#### Technical Features

- Moving averages: SMA (3, 10, 20), EMA (10, 20)
- Momentum: RSI (14)
- Trend: MACD (12, 26, 9)
- Volatility: Bollinger Bands (20, 2), rolling volatility (20)
- Volume: OBV (On-Balance Volume)
- Returns: 1, 3, 5 bar returns

All prefixed with `tech_`.

#### News Features

- **VADER Sentiment**: Compound score from VADER sentiment analyzer
- **Word Counts**: Positive, negative, uncertain word counts (finance lexicon)
- **Aggregation**: Time-decayed aggregation to bar level
  - Lookback window (default: 4h)
  - Exponential decay half-life (default: 1h)
  - Features: news count, time since last news, source diversity, weighted sentiment

All prefixed with `news_`.

### Model Training

Three baseline models are supported:
- **Logistic Regression**: With L2 regularization
- **Linear SVM**: With probability calibration
- **XGBoost**: Gradient boosting classifier

Models are trained with:
- Time-based train/val/test splits (60/20/20)
- StandardScaler (fit on train only)
- Hyperparameter tuning via GridSearchCV
- Probability calibration (optional)

### Backtesting

The backtesting engine implements a **long/flat** policy:
- Go **long** if predicted probability > threshold
- Stay **flat** otherwise

Metrics computed:
- ROI (Return on Investment)
- Sharpe Ratio
- Maximum Drawdown
- Hit Rate

Threshold can be optimized on validation set (maximize Sharpe or F1).

## Configuration

Edit `conf/config.yaml` to customize:

- Data directories
- Pipeline settings (horizon, lookback, decay)
- Model selection
- Backtest parameters
- UI defaults

## Extending the Lexicon

To add more finance-related words, edit `src/features/text_lexicon.py`:

```python
POSITIVE_WORDS = [
    "profit", "gain", "growth", ...  # Add your words
]

NEGATIVE_WORDS = [
    "loss", "decline", "fall", ...  # Add your words
]

UNCERTAIN_WORDS = [
    "uncertain", "volatile", ...  # Add your words
]
```

## Switching Horizons

To use a different horizon:

1. Update `conf/config.yaml` → `pipeline.initial_horizon`
2. Or use the sidebar in the Streamlit app to select a different horizon
3. Rebuild features in the Feature Builder page

Note: News aggregation is currently configured for 15m bars. Adjust `news_lookback` in config if using different horizons.

## Notes

- All timestamps are stored as timezone-aware UTC
- Charts are assumed to be in GMT (converted to UTC)
- News timestamps are parsed with their timezone offsets and converted to UTC
- Features are computed with NaN-safe warmups (early rows may have NaN)
- Models are saved to `models/saved/` with format: `{ticker}_{horizon}_{model}.pkl`

## Troubleshooting

**Import errors**: Make sure you're running from the project root and `src/` is in Python path.

**VADER lexicon not found**: It will be automatically downloaded on first use. If issues persist, run:
```python
import nltk
nltk.download('vader_lexicon')
```

**No data loaded**: Check that CSV files follow the naming convention and have the correct format.

**Feature building fails**: Ensure you have enough historical bars for technical indicators (e.g., SMA 20 needs at least 20 bars).

## License

This project is for educational purposes (CSE-573).

