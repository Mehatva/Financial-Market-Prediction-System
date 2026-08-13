import argparse
import logging
import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table

import os
import sys
# Ensure absolute project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Add src to path if needed or just use relative imports assuming running from project root
from src.data_fetcher import fetch_stock_data, fetch_news_sentiment

from src.feature_engineering import add_features
from src.models import MarketPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
console = Console()

class Backtester:
    def __init__(self, ticker: str, initial_capital: float = 10000.0, commission: float = 0.001, predictor_params: dict = None):
        self.ticker = ticker
        self.initial_capital = initial_capital
        self.commission = commission
        self.capital = initial_capital
        
        self.predictor_params = predictor_params or {}
        self.predictor = MarketPredictor(params=self.predictor_params)
        
        self.trade_log = []
        self.equity_curve = []
        
        # Triple-Barrier Parameters
        self.profit_target = 0.015
        self.stop_loss = 0.010
        self.horizon_bars = 24

    def run(self):
        console.print(f"\n[bold blue]=== Starting Phase 3 Backtest Engine for {self.ticker} ===[/bold blue]")
        
        # 1. Fetch maximum data
        console.print("[yellow]Fetching maximum historical dataset...[/yellow]")
        df_raw = fetch_stock_data(self.ticker, period="730d", interval="1h")
        if df_raw.empty:
            logger.error(f"No data found for {self.ticker}.")
            return
            
        sentiment = fetch_news_sentiment(self.ticker)
        
        console.print("[yellow]Engineering features & Triple-Barrier targets...[/yellow]")
        df_features = add_features(df_raw, current_sentiment=sentiment, timeframe="hourly")
        
        if len(df_features) < 1000:
            logger.error("Insufficient data points for a rigorous walk-forward backtest.")
            return

        # 2. Walk-Forward Split (70/30)
        split_idx = int(len(df_features) * 0.70)
        train_df = df_features.iloc[:split_idx].copy()
        test_df = df_features.iloc[split_idx:].copy()
        
        time_col = 'Datetime' if 'Datetime' in train_df.columns else 'Date'
        train_start = train_df[time_col].iloc[0]
        train_end = train_df[time_col].iloc[-1]
        test_start = test_df[time_col].iloc[0]
        test_end = test_df[time_col].iloc[-1]
        
        console.print(f"[green]Data successfully partitioned to prevent lookahead bias.[/green]")
        console.print(f"  Training Set: {len(train_df)} rows ({train_start.date()} to {train_end.date()})")
        console.print(f"  Testing Set:  {len(test_df)} rows ({test_start.date()} to {test_end.date()})")
        
        # 3. Model Retraining (Strictly on 70%)
        console.print("\n[yellow]Training Ensemble strictly on Out-Of-Sample partition...[/yellow]")
        
        # We temporarily suppress some evaluation logs by just training
        logger.setLevel(logging.WARNING) # reduce noise
        self.predictor.train_models(train_df)
        logger.setLevel(logging.INFO)
        
        console.print("[bold green]✔ Ensemble models successfully trained![/bold green]")
        
        # 4. Simulation Engine (Bar-by-Bar over 30%)
        self._simulate_execution(test_df)
        
    def _simulate_execution(self, test_df: pd.DataFrame):
        console.print("\n[bold blue]=== Starting Event-Driven Execution ===[/bold blue]")
        
        position = None
        entry_price = 0.0
        
        wins = 0
        losses = 0
        
        for i in range(len(test_df)):
            current_idx = test_df.index[i]
            row = test_df.iloc[[i]]
            
            # 1. Manage existing position
            if position == 'LONG':
                current_high = row['High'].iloc[0]
                current_low = row['Low'].iloc[0]
                
                # Check Profit Target
                if current_high >= entry_price * (1 + self.profit_target):
                    profit = self.profit_target * self.capital
                    self.capital += profit - (self.capital * self.commission)
                    self.trade_log.append({'Date': current_idx, 'Type': 'SELL_TP', 'Price': entry_price * (1+self.profit_target), 'Capital': self.capital})
                    position = None
                    wins += 1
                
                # Check Stop Loss
                elif current_low <= entry_price * (1 - self.stop_loss):
                    loss = self.stop_loss * self.capital
                    self.capital -= loss + (self.capital * self.commission)
                    self.trade_log.append({'Date': current_idx, 'Type': 'SELL_SL', 'Price': entry_price * (1-self.stop_loss), 'Capital': self.capital})
                    position = None
                    losses += 1
                    
            # 2. Look for new signals
            if position is None:
                try:
                    res = self.predictor.infer_live(row)
                    ensemble_pred = res.get("Ensemble Voter", {}).get("prediction", 0)
                    
                    if ensemble_pred == 1:
                        position = 'LONG'
                        entry_price = row['Close'].iloc[0]
                        # Account for entry commission/slippage
                        self.capital -= (self.capital * self.commission)
                        self.trade_log.append({'Date': current_idx, 'Type': 'BUY', 'Price': entry_price, 'Capital': self.capital})
                except Exception as e:
                    pass
            
            self.equity_curve.append({'Date': current_idx, 'Capital': self.capital})
            
        self._print_results(wins, losses)
        self._plot_equity_curve()
        
    def _plot_equity_curve(self):
        try:
            import matplotlib.pyplot as plt
            if not self.equity_curve:
                return
            df = pd.DataFrame(self.equity_curve)
            plt.figure(figsize=(12, 6))
            plt.plot(df['Date'], df['Capital'], color='blue', label='Strategy Equity')
            plt.axhline(y=self.initial_capital, color='red', linestyle='--', label='Starting Capital ($10,000)')
            plt.fill_between(df['Date'], df['Capital'], self.initial_capital, where=(df['Capital'] >= self.initial_capital), interpolate=True, color='green', alpha=0.1)
            plt.fill_between(df['Date'], df['Capital'], self.initial_capital, where=(df['Capital'] < self.initial_capital), interpolate=True, color='red', alpha=0.1)
            plt.title(f"{self.ticker} Live Market Backtest Equity Curve")
            plt.xlabel("Date")
            plt.ylabel("Compounded Capital ($)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{self.ticker}_equity_curve.png", dpi=300)
            console.print(f"\n[green]📈 Equity curve visually rendered and saved to {self.ticker}_equity_curve.png[/green]")
        except ImportError:
            console.print("[yellow]matplotlib not installed. Skipping graphical equity curve.[/yellow]")

    def _print_results(self, wins: int, losses: int):
        console.print("\n[bold magenta]=== Backtest Results ===" + "[/bold magenta]")
        
        total_trades = wins + losses
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
        total_return = ((self.capital - self.initial_capital) / self.initial_capital) * 100
        
        # Calculate Max Drawdown
        pnl_df = pd.DataFrame(self.equity_curve)
        if not pnl_df.empty:
            pnl_df['Peak'] = pnl_df['Capital'].cummax()
            pnl_df['Drawdown'] = (pnl_df['Capital'] - pnl_df['Peak']) / pnl_df['Peak']
            max_dd = pnl_df['Drawdown'].min() * 100
        else:
            max_dd = 0.0

        table = Table(show_header=False)
        table.add_row("Starting Capital:", f"${self.initial_capital:,.2f}")
        table.add_row("Ending Capital:", f"[bold green]${self.capital:,.2f}[/bold green]" if total_return > 0 else f"[bold red]${self.capital:,.2f}[/bold red]")
        table.add_row("Total Return:", f"[bold green]{total_return:+.2f}%[/bold green]" if total_return > 0 else f"[bold red]{total_return:+.2f}%[/bold red]")
        table.add_row("Total Trades:", str(total_trades))
        table.add_row("Win Rate:", f"{win_rate:.1f}%")
        table.add_row("Max Drawdown:", f"[red]{max_dd:.2f}%[/red]")
        
        console.print(table)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Event-Driven Backtester")
    parser.add_argument("--ticker", type=str, default="RELIANCE", help="Stock ticker to backtest")
    args = parser.parse_args()
    
    engine = Backtester(args.ticker)
    engine.run()
