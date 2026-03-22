import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_fetcher import fetch_stock_data, fetch_news_sentiment
from feature_engineering import add_features
from models import MarketPredictor

print("Fetching data...")
df = fetch_stock_data("AAPL", period="730d", interval="1h")
sentiment = fetch_news_sentiment("AAPL")

print("Engineering features...")
df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.0, timeframe="hourly")

print("Running fast train_and_predict...")
predictor = MarketPredictor()
results = predictor.train_and_predict(df_features)
print(results)
print("SUCCESS!")
