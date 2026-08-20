import argparse
import logging
from data_fetcher import fetch_stock_data, fetch_news_sentiment
from feature_engineering import add_features
from models import MarketPredictor

# Set up logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Interval → sensible default (period, move_threshold, timeframe label)
INTERVAL_DEFAULTS = {
    "1d":  {"period": "5y",   "move_threshold": 0.005, "timeframe": "daily"},
    "1h":  {"period": "730d", "move_threshold": 0.002, "timeframe": "hourly"},
    "5m":  {"period": "60d",  "move_threshold": 0.001, "timeframe": "hourly"},
    "15m": {"period": "60d",  "move_threshold": 0.001, "timeframe": "hourly"},
}

def main():
    parser = argparse.ArgumentParser(description="Financial Market Prediction System")
    parser.add_argument("--ticker",    type=str,   default="RELIANCE",  help="Stock ticker symbol (e.g., RELIANCE)")
    parser.add_argument("--interval",  type=str,   default="1h",
                        choices=["1d", "1h", "5m", "15m"],
                        help="Bar interval: '1d' (daily, 5y), '1h' (hourly, 730d), '5m' (5-min, 60d)")
    parser.add_argument("--period",    type=str,   default=None,
                        help="Override historical period (e.g. '730d'). Auto-set from --interval if not provided.")
    parser.add_argument("--move-threshold", type=float, default=None,
                        help="Minimum next-bar move to include in training. Auto-set from --interval if not provided.")
    args = parser.parse_args()

    # Apply smart defaults based on chosen interval
    defaults = INTERVAL_DEFAULTS.get(args.interval, INTERVAL_DEFAULTS["1d"])
    period          = args.period         or defaults["period"]
    move_threshold  = args.move_threshold or defaults["move_threshold"]
    timeframe       = defaults["timeframe"]

    logger.info("=" * 60)
    logger.info(f"  Financial Market Prediction System — {args.ticker}")
    logger.info(f"  Interval: {args.interval}  |  Period: {period}  |  Timeframe: {timeframe}")
    logger.info(f"  Move threshold filter: >= {move_threshold*100:.2f}%")
    logger.info("=" * 60)

    # Step 1: Fetch Data + News Sentiment
    df = fetch_stock_data(ticker=args.ticker, period=period, interval=args.interval)
    if df.empty:
        logger.error("Data fetching failed. Exiting pipeline.")
        return
    logger.info(f"Fetched {len(df)} bars for {args.ticker} at {args.interval} interval.")
    sentiment = fetch_news_sentiment(args.ticker)

    # Step 2: Feature Engineering
    df_features = add_features(
        df,
        current_sentiment=sentiment,
        move_threshold=move_threshold,
        timeframe=timeframe
    )
    logger.info(f"Engineered features. Dataset shape after filtering: {df_features.shape}")

    if len(df_features) < 100:
        logger.error(
            f"Too few rows ({len(df_features)}) after filtering. "
            "Try reducing --move-threshold or using a longer --period."
        )
        return

    # Step 3: Model Evaluation
    logger.info("-" * 60)
    logger.info("Evaluating Models...")
    predictor = MarketPredictor()
    try:
        results = predictor.evaluate_models(df_features)

        # ── TABLE 1: Overall Accuracy ─────────────────────────────────────────
        logger.info("=" * 60)
        logger.info(f"TABLE 1: OVERALL ACCURACY ({args.interval} bars, all predictions)")
        logger.info("=" * 60)
        logger.info(f"  {'Model':<22} {'Accuracy':>10}  {'Std Dev':>10}")
        logger.info(f"  {'-'*22}  {'-'*10}  {'-'*10}")
        best_acc = max(m['mean_accuracy'] for m in results.values())
        for model_name, metrics in results.items():
            acc  = metrics['mean_accuracy'] * 100
            std  = metrics['std_accuracy'] * 100
            flag = " <-- BEST" if metrics['mean_accuracy'] == best_acc else ""
            logger.info(f"  {model_name:<22} {acc:>9.2f}%  {std:>9.2f}%{flag}")
        logger.info("=" * 60)

        # ── TABLE 2: Confidence-Thresholded Accuracy ──────────────────────────
        logger.info(f"TABLE 2: HIGH-CONFIDENCE PREDICTIONS (>= 65% confidence, {args.interval} bars)")
        logger.info("=" * 60)
        logger.info(f"  {'Model':<22} {'Conf. Acc':>10}  {'Coverage':>10}")
        logger.info(f"  {'-'*22}  {'-'*10}  {'-'*10}")
        best_thresh = max(m.get('thresh_accuracy', 0) for m in results.values())
        for model_name, metrics in results.items():
            thresh = metrics.get('thresh_accuracy', 0) * 100
            cov    = metrics.get('coverage', 0) * 100
            flag   = " <-- BEST" if metrics.get('thresh_accuracy', 0) == best_thresh else ""
            logger.info(f"  {model_name:<22} {thresh:>9.2f}%  {cov:>9.1f}%{flag}")
        logger.info("=" * 60)
        logger.info("  Coverage = % of bars where a high-confidence signal fires.")
        logger.info("  In a real trading system, ONLY trade on high-confidence bars.")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error during evaluation: {e}", exc_info=True)

if __name__ == "__main__":
    main()
