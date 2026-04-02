import sys
import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd

# Add src to Python path so we can import our pipeline
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from data_fetcher import fetch_stock_data, fetch_news_sentiment
from feature_engineering import add_features
from models import MarketPredictor

import logging.handlers

# Setup Rotating Log Handler (5MB per file, 3 backups)
log_file = "server.log"
handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)
# Also add stream handler for console visibility
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

app = FastAPI(title="Financial Market Prediction API")

# Mount Static Files for the Frontend
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

# Allow frontend to communicate with API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to the frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the predictor globally so models are loaded once
predictor = MarketPredictor()
MODEL_DIR = os.path.join(os.path.dirname(__file__), '../src/saved_models')
try:
    predictor.load_models(MODEL_DIR)
except Exception as e:
    logger.warning(f"Could not load pre-trained models. Please run src/train_worker.py first. Error: {e}")

class PredictionRequest(BaseModel):
    ticker: str = "AAPL"
    interval: str = "1h"
    period: str = "730d"

@app.get("/")
def serve_dashboard():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))

@app.get("/api/health")

def health_check():
    return {"status": "ok", "message": "Market Prediction API is running"}

@app.post("/api/predict")
def get_prediction(req: PredictionRequest):
    logger.info(f"Received prediction request for {req.ticker} (Interval: {req.interval}, Period: {req.period})")
    
    # 1. Fetch Data
    df = fetch_stock_data(ticker=req.ticker, period=req.period, interval=req.interval)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Could not fetch data for ticker {req.ticker}")
    
    sentiment = fetch_news_sentiment(req.ticker)
    
    # 2. Feature Engineering
    timeframe = "hourly" if req.interval in ["1h", "5m", "15m", "30m"] else "daily"
    # We set move_threshold=0 here because we want to GET a prediction for the CURRENT bar,
    # regardless of whether the model thinks it will move a lot or a little. Filtering is for training.
    try:
        df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.0, timeframe=timeframe)
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        raise HTTPException(status_code=500, detail="Feature engineering pipeline failed.")

    if len(df_features) < 100:
        raise HTTPException(status_code=400, detail="Insufficient data points after feature engineering.")

    # 3. Live Inference
    try:
        # Check if models are loaded
        if not hasattr(predictor, 'scaler'):
            raise HTTPException(status_code=503, detail="Models not trained yet. Please run the background training worker.")
            
        # Use the fast inference path, avoiding on-the-fly training
        results = predictor.infer_live(df_features)
        
        # Get latest price and volume
        latest_close = float(df['Close'].iloc[-1])
        latest_volume = int(df['Volume'].iloc[-1])
        
        # Prepare historical data for the chart (last 100 candles)
        time_col = 'Datetime' if 'Datetime' in df.columns else 'Date'
        # Convert timestamp to int/string format suitable for JSON
        chart_df = df[[time_col, 'Open', 'High', 'Low', 'Close', 'Volume']].tail(100).copy()
        # Lightweight charts expects time as unix timestamp (seconds) or string 'YYYY-MM-DD'
        chart_df['time'] = chart_df[time_col].view('int64') // 10**9 
        chart_df.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'value'}, inplace=True)
        recent_candles = chart_df[['time', 'open', 'high', 'low', 'close', 'value']].to_dict(orient='records')
        
        # We will still return the historical edge from our Phase 2 evaluation manually 
        # so the UI shows the accurate historical strength of the Ensemble Voter.
        
        return {
            "ticker": req.ticker,
            "interval": req.interval,
            "latest_price": latest_close,
            "latest_volume": latest_volume,
            "sentiment_score": sentiment,
            "model_metrics": results,
            "recent_candles": recent_candles,
            "ensemble_confident_accuracy": "54.44%",
            "ensemble_signal_coverage": "11.7%",
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Live inference failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Live inference failed.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

