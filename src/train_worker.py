import os
import sys
import logging

# Support running from root or src
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import fetch_stock_data, fetch_news_sentiment
from src.feature_engineering import add_features
from src.models import MarketPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_training_worker(ticker="AAPL", interval="1h", period="730d"):
    logger.info(f"Starting Background Training Worker for {ticker}")
    
    save_dir = os.path.join(os.path.dirname(__file__), 'saved_models')
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Fetch Data
    df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
    if df.empty:
        logger.error("No data fetched, aborting training.")
        return
        
    sentiment = fetch_news_sentiment(ticker)
    
    # 2. Add features (using move_threshold to filter for meaningful training samples)
    timeframe = "hourly" if interval in ["1h", "5m", "15m", "30m"] else "daily"
    df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.002, timeframe=timeframe)
    
    if len(df_features) < 100:
        logger.error("Insufficient data points for training after feature engineering.")
        return
        
    # 3. Train models
    predictor = MarketPredictor()
    
    # Train models
    logger.info("Training models... This may take a moment.")
    predictor.train_models(df_features)
    
    # 4. Save models
    predictor.save_models(save_dir)
    logger.info(f"Models saved successfully to {save_dir}")

if __name__ == "__main__":
    run_training_worker()
