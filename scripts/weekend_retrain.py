import os
import sys
import logging
import asyncio

# Ensure src can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import fetch_stock_data, fetch_news_sentiment
from src.feature_engineering import add_features
from src.models import MarketPredictor
from src.database.db_manager import DBManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def get_all_tickers():
    db = DBManager()
    await db.connect()
    tickers = await db.get_all_tickers()
    await db.close()
    return [t['symbol'] for t in tickers]

def retrain_ticker(ticker, base_model_dir):
    logger.info(f"--- Starting Weekend Retrain for {ticker} ---")
    
    save_dir = os.path.join(base_model_dir, ticker)
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Fetch 59 days of 15m data (max allowed by yfinance for 15m)
    # Angel One historical API could be used here, but yfinance is free
    yf_ticker = f"{ticker}.NS" if not ticker.endswith(".NS") else ticker
    df = fetch_stock_data(ticker=yf_ticker, period="59d", interval="15m")
    
    if df is None or df.empty:
        logger.error(f"No data fetched for {ticker}, skipping retraining.")
        return False
        
    sentiment = fetch_news_sentiment(ticker)
    
    # 2. Add features
    try:
        df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.002, timeframe="hourly")
    except Exception as e:
        logger.error(f"Feature engineering failed for {ticker}: {e}")
        return False
        
    if len(df_features) < 100:
        logger.error(f"Insufficient data points for {ticker} after feature engineering.")
        return False
        
    # 3. Train models
    predictor = MarketPredictor()
    logger.info(f"Training models for {ticker} on {len(df_features)} rows...")
    
    try:
        predictor.train_models(df_features)
    except Exception as e:
        logger.error(f"Model training failed for {ticker}: {e}")
        return False
        
    # 4. Overwrite old models
    predictor.save_models(save_dir)
    logger.info(f"✔ Successfully retrained and hot-swapped models for {ticker} at {save_dir}")
    return True

async def main():
    logger.info("Starting Automated Weekend Retraining Pipeline...")
    tickers = await get_all_tickers()
    
    if not tickers:
        logger.error("No tickers found in database!")
        return
        
    base_model_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'live_trader')
    
    success_count = 0
    for ticker in tickers:
        if retrain_ticker(ticker, base_model_dir):
            success_count += 1
            
    logger.info(f"Weekend Retraining Complete! Successfully retrained {success_count}/{len(tickers)} models.")

if __name__ == "__main__":
    asyncio.run(main())
