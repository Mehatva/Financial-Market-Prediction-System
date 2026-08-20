import argparse
import sys
import os
import json
import logging
import optuna

# Ensure absolute project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.backtester import Backtester
from rich.console import Console

console = Console()
logging.basicConfig(level=logging.ERROR) # Suppress all the backtest info noise during tuning

def objective(trial, ticker):
    # 1. Define the mathematical search space for Hyperparameters
    params = {
        "skip_dl": True, # Always skip deep learning for rapid iteration
        
        # Logistic Regression 
        "lr_C": trial.suggest_float("lr_C", 0.01, 10.0, log=True),
        
        # XGBoost Architecture
        "xgb_n_estimators": trial.suggest_int("xgb_n_estimators", 50, 200, step=50),
        "xgb_max_depth": trial.suggest_int("xgb_max_depth", 3, 10),
        "xgb_learning_rate": trial.suggest_float("xgb_learning_rate", 0.01, 0.2, log=True),
        
        # Random Forest Architecture
        "rf_n_estimators": trial.suggest_int("rf_n_estimators", 50, 300, step=50),
        "rf_max_depth": trial.suggest_int("rf_max_depth", 5, 25),
        
        # Gradient Boosting Architecture
        "gbm_learning_rate": trial.suggest_float("gbm_learning_rate", 0.01, 0.2, log=True),
        "gbm_max_iter": trial.suggest_int("gbm_max_iter", 50, 200, step=50),
        "gbm_max_depth": trial.suggest_int("gbm_max_depth", 3, 15),
        
        # Candle Pattern GBM
        "cgbm_learning_rate": trial.suggest_float("cgbm_learning_rate", 0.01, 0.2, log=True),
        "cgbm_max_iter": trial.suggest_int("cgbm_max_iter", 50, 200, step=50),
        "cgbm_max_depth": trial.suggest_int("cgbm_max_depth", 3, 15),
    }

    # 2. Spawn a sandboxed Backtester engine for this specific Trial
    try:
        engine = Backtester(ticker=ticker, predictor_params=params)
        
        # Suppress prints from Backtester
        console.quiet = True 
        engine.run()
        console.quiet = False
        
        # 3. Calculate Objective Metric (Maximize Total Portfolio Return)
        # Note: If ending capital is exactly initial_capital (0 trades), return -100 so optuna hates it
        total_return = ((engine.capital - engine.initial_capital) / engine.initial_capital) * 100
        total_trades = len([t for t in engine.trade_log if t['Type'] == 'BUY'])
        
        if total_trades < 5:
            return -100.0 # Heavily penalize configurations that are too scared to trade
            
        return total_return
        
    except Exception as e:
        console.quiet = False
        return -100.0 # Penalize mathematical errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter Optuna Engine")
    parser.add_argument("--ticker", type=str, default="RELIANCE", help="Stock ticker to optimize for")
    parser.add_argument("--trials", type=int, default=50, help="Number of simulated backtests to launch")
    args = parser.parse_args()

    console.print(f"\n[bold green]=== Launching Optuna Engine ({args.trials} Trials) for {args.ticker} ===[/bold green]")
    console.print("The Engine will attempt to brute-force the mathematical peak of Machine Learning architectures.\n")
    
    study = optuna.create_study(direction="maximize", study_name=f"{args.ticker}_ML_Optimization")
    study.optimize(lambda trial: objective(trial, args.ticker), n_trials=args.trials, n_jobs=1) # n_jobs=1 for thread safety with yfinance cache
    
    console.print("\n[bold magenta]=== Optimization Complete ===[/bold magenta]")
    
    best_value = study.best_value
    best_params = study.best_params
    
    console.print(f"Peak Out-of-Sample Return Achieved: [bold green]{best_value:+.2f}%[/bold green]")
    console.print("Best Architectural Configuration:")
    for key, value in best_params.items():
        console.print(f"  {key}: {value}")
        
    # Save the absolute best parameters to disk for the Live Bot to load natively
    with open("best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)
        
    console.print("\n[bold green]✔ best_params.json successfully written to root directory![/bold green]")
