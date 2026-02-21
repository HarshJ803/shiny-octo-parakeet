import pandas as pd
import numpy as np
import pandas_ta as ta
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
import random
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_mock_data(tickers=['AAPL', 'GOOGL', 'MSFT'], days=200):
    """
    Generates synthetic stock price (OHLCV) and news data for testing.
    """
    logging.info("Generating mock data...")

    # Generate dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, end=end_date, freq='B') # Business days

    stock_data = []
    news_data = []

    for ticker in tickers:
        # Generate random walk for stock prices
        price = 100.0
        prices = []
        for _ in range(len(dates)):
            change = np.random.normal(0, 1) # Mean 0, Std 1
            price += change
            prices.append(max(price, 1.0)) # Ensure positive price

        df_ticker = pd.DataFrame({
            'Ticker': ticker,
            'Date': dates,
            'Open': [p + np.random.normal(0, 0.5) for p in prices],
            'High': [p + abs(np.random.normal(0, 0.5)) + 0.5 for p in prices],
            'Low': [p - abs(np.random.normal(0, 0.5)) - 0.5 for p in prices],
            'Close': prices,
            'Volume': np.random.randint(100000, 1000000, size=len(dates))
        })
        stock_data.append(df_ticker)

        # Generate random news events
        num_news = int(len(dates) * 0.3) # News on 30% of days
        news_dates = np.random.choice(dates, num_news, replace=False)

        headlines = [
            "Earnings beat expectations",
            "CEO steps down",
            "New product launch announced",
            "Market volatility increases",
            "Analyst upgrade",
            "Analyst downgrade",
            "Regulatory concerns",
            "Partnership announced",
            "Quarterly losses reported",
            "Dividend increase"
        ]

        for d in news_dates:
            news_data.append({
                'Ticker': ticker,
                'EventDate': d, # The event date we care about
                'PublishDate': d - timedelta(days=np.random.randint(0, 5)), # Published shortly before
                'Headline': random.choice(headlines)
            })

    df_stocks = pd.concat(stock_data).sort_values(['Ticker', 'Date']).reset_index(drop=True)
    df_news = pd.DataFrame(news_data).sort_values(['Ticker', 'PublishDate']).reset_index(drop=True)

    logging.info(f"Generated {len(df_stocks)} stock rows and {len(df_news)} news items.")
    return df_stocks, df_news

def add_tech_indicators(df):
    """
    Calculates technical indicators using pandas-ta.
    """
    logging.info("Calculating technical indicators...")
    # Ensure sorted by Date for calculations
    df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)

    # We must calculate indicators per ticker
    results = []
    for ticker in df['Ticker'].unique():
        stock_df = df[df['Ticker'] == ticker].copy().set_index('Date')

        # Basic indicators
        stock_df.ta.sma(length=14, append=True)
        stock_df.ta.ema(length=14, append=True)
        stock_df.ta.macd(append=True)
        stock_df.ta.rsi(length=14, append=True)
        stock_df.ta.roc(length=10, append=True)

        # Bollinger Bands
        stock_df.ta.bbands(length=20, std=2, append=True)
        # Calculate BB Width if not present, or use the one provided by pandas-ta (BBB)
        # Find the BBU and BBL columns dynamically to be safe
        bbu_col = [c for c in stock_df.columns if c.startswith('BBU_') and '20' in c]
        bbl_col = [c for c in stock_df.columns if c.startswith('BBL_') and '20' in c]
        if bbu_col and bbl_col:
            stock_df['BB_width'] = stock_df[bbu_col[0]] - stock_df[bbl_col[0]]
        else:
            # Fallback
            stock_df['BB_width'] = 0

        # ATR
        stock_df.ta.atr(length=14, append=True)

        # OBV
        stock_df.ta.obv(append=True)

        # Reset index to make Date a column again
        stock_df = stock_df.reset_index()
        results.append(stock_df)

    df_ind = pd.concat(results).sort_values(['Ticker', 'Date']).reset_index(drop=True)
    return df_ind

def get_sentiment_batch(headlines, model_name="yiyanghkust/finbert-tone"):
    """
    Batched sentiment analysis.
    Falls back to mock if transformers/torch not available or model load fails.
    """
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch

        logging.info(f"Loading sentiment model {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)

        scores = []
        # Process in batches of 32
        batch_size = 32
        for i in range(0, len(headlines), batch_size):
            batch = headlines[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=1).numpy()

            # Mapping based on common FinBERT usage:
            # 0: Neutral, 1: Positive, 2: Negative
            mapped_scores = []
            for p in preds:
                if p == 0: val = 0 # Neutral
                elif p == 1: val = 1 # Positive
                elif p == 2: val = -1 # Negative
                else: val = 0
                mapped_scores.append(val)
            scores.extend(mapped_scores)

        return scores

    except Exception as e:
        logging.warning(f"Sentiment model failed to load or run: {e}. Using mock sentiment.")
        # Mock sentiment: Random choice
        return [random.choice([-1, 0, 1]) for _ in headlines]

def prepare_data(df_stocks, df_news):
    """
    Merges data and fixes LOOK-AHEAD BIAS.
    Target: Return on EventDate (T)
    Features: Technicals from T-1, News from [T-30, T)
    """
    logging.info("Preparing data...")

    # 1. Calculate Technical Indicators on full stock history
    df_tech = add_tech_indicators(df_stocks)

    # 2. Calculate Forward Return (The Target)
    # We want to predict the return of the EventDate.
    # Return = (Close_T - Close_{T-1}) / Close_{T-1}
    # This is exactly what pct_change() gives at index T.
    df_tech['Target_Return'] = df_tech.groupby('Ticker')['Close'].pct_change()

    # 3. Shift Technical Features
    # We cannot use Technicals at T to predict Return at T (leakage).
    # We must use Technicals at T-1.
    feature_cols = [c for c in df_tech.columns if c not in ['Ticker', 'Date', 'Target_Return', 'Open', 'High', 'Low', 'Close', 'Volume']]

    # Create shifted features
    df_shifted = df_tech.copy()
    for col in feature_cols:
        df_shifted[f'{col}_prev'] = df_shifted.groupby('Ticker')[col].shift(1)

    # We also need the Close_{T-1} to calculate the return if we wanted to be explicit, but we have Target_Return.
    # So now, at row T, we have Target_Return (T) and Features_prev (T-1).

    # 4. Process Sentiment
    # Aggregate news before the event
    df_news['SentimentScore'] = get_sentiment_batch(df_news['Headline'].tolist())

    # Merge events with stock data
    events = []

    for (ticker, event_date), group in df_news.groupby(['Ticker', 'EventDate']):
        # We need the stock row for this event_date
        stock_row = df_shifted[(df_shifted['Ticker'] == ticker) & (df_shifted['Date'] == event_date)]
        if stock_row.empty:
            continue

        # Extract features (T-1) and Target (T)
        row = stock_row.iloc[0].to_dict()

        # Aggregate sentiment (Strictly before event_date)
        # Assuming EventDate is just a date, and PublishDate has time.
        # If both are just dates, we use < event_date.
        relevant_news = group[group['PublishDate'] < event_date]

        if not relevant_news.empty:
            avg_sentiment = relevant_news['SentimentScore'].mean()
            news_count = len(relevant_news)
        else:
            avg_sentiment = 0
            news_count = 0

        row['Sentiment_Avg'] = avg_sentiment
        row['News_Count'] = news_count

        events.append(row)

    df_final = pd.DataFrame(events)

    # Filter columns to keep only shifted features and new sentiment features
    keep_cols = [c for c in df_final.columns if c.endswith('_prev')] + ['Sentiment_Avg', 'News_Count', 'Target_Return', 'Ticker', 'Date']
    df_final = df_final[keep_cols]

    # Drop NaNs (due to shifting or missing indicators)
    df_final = df_final.dropna()

    logging.info(f"Prepared {len(df_final)} event rows for modeling.")
    return df_final

def train_evaluate(df):
    from sklearn.ensemble import RandomForestRegressor, VotingRegressor
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

    logging.info("Training and Evaluating models...")

    # Sort by date to ensure time order
    df = df.sort_values('Date').reset_index(drop=True)

    features = [c for c in df.columns if c not in ['Target_Return', 'Ticker', 'Date']]
    target = 'Target_Return'

    X = df[features]
    y = df[target]

    # Train/Test Split (Time Based)
    # Use last 20% for testing
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logging.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Models
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    xgb = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    ridge = Ridge(alpha=1.0)

    # Ensemble
    ensemble = VotingRegressor([('rf', rf), ('xgb', xgb), ('ridge', ridge)])

    # Train
    ensemble.fit(X_train, y_train)

    # Predict
    y_pred = ensemble.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Directional Accuracy
    y_test_sign = np.sign(y_test)
    y_pred_sign = np.sign(y_pred)
    acc = accuracy_score(y_test_sign, y_pred_sign)

    print("\n" + "="*30)
    print("MODEL PERFORMANCE (Out-of-Sample)")
    print("="*30)
    print(f"MAE:  {mae:.5f}")
    print(f"RMSE: {rmse:.5f}")
    print(f"Directional Accuracy: {acc:.2%}")
    print("="*30)

    return ensemble

if __name__ == "__main__":
    # 1. Generate Mock Data
    df_stocks, df_news = generate_mock_data()

    # 2. Prepare Data (Feature Engineering + Leakage Fix)
    df_model = prepare_data(df_stocks, df_news)

    # 3. Train and Evaluate
    if not df_model.empty:
        model = train_evaluate(df_model)
    else:
        logging.error("No data available for modeling.")
