import sys
from src.data_fetcher import fetch_stock_data
from src.feature_engineering import add_features
from src.models import MarketPredictor
import pandas as pd

print("Fetching data...")
df = fetch_stock_data("RELIANCE", period="150d", interval="1h")
print("Total rows fetched:", len(df))
print("Adding features...")
df_feats = add_features(df, timeframe="hourly")
print("Rows after feature engineering:", len(df_feats))

# Drop object/datetime cols
X = df_feats.drop(columns=['Target', 'Datetime', 'Date'], errors='ignore').select_dtypes(include=['number']).dropna()
y = df_feats.loc[X.index, 'Target']

print("\nFeatures in DataFrame:")
print(X.columns.tolist())

# Train RF manually to get feature importances
if len(X) > 0:
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X, y)

    importances = pd.Series(rf.feature_importances_, index=X.columns)
    print("\nTop 15 Most Important Features:")
    print(importances.sort_values(ascending=False).head(15))
else:
    print("No rows left after dropna!")
