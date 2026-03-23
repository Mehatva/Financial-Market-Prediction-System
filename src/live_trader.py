"""
src/live_trader.py
==================
Phase 2: Live AI Trading Bot for Indian Markets (Angel One)

This script connects to the Angel One SmartAPI and automatically
executes buy/sell orders based on the ML Ensemble signals.

Usage:
    python src/live_trader.py --ticker RELIANCE
    python src/live_trader.py --ticker RELIANCE --paper
"""
import os
import sys
import time
import json
import csv
import logging
import argparse
from datetime import datetime, timedelta
import pytz

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.data_fetcher import fetch_stock_data, fetch_news_sentiment
from src.feature_engineering import add_features
from src.models import MarketPredictor
from src.utils import get_smartapi_client, get_token_info

load_dotenv()

console = Console()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 3600
POSITION_PCT = 0.95
PROFIT_TARGET_PCT = 0.015
STOP_LOSS_PCT = 0.010

ET_TZ = pytz.timezone("Asia/Kolkata")
MARKET_OPEN_HOUR  = 9
MARKET_OPEN_MIN   = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MIN  = 30

def is_market_open() -> bool:
    now_et = datetime.now(ET_TZ)
    if now_et.weekday() >= 5:
        return False
    market_open  = now_et.replace(hour=MARKET_OPEN_HOUR,  minute=MARKET_OPEN_MIN,  second=0, microsecond=0)
    market_close = now_et.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0, microsecond=0)
    return market_open <= now_et < market_close

def seconds_until_next_open() -> int:
    now_et = datetime.now(ET_TZ)
    days_ahead = 0
    candidate = now_et
    while True:
        candidate += timedelta(days=1) if days_ahead > 0 else timedelta(seconds=0)
        days_ahead += 1
        if candidate.weekday() < 5:
            next_open = candidate.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN, second=0, microsecond=0)
            if next_open > now_et:
                break
        if days_ahead > 7:
            break
    diff = (next_open - now_et).total_seconds()
    return max(int(diff), 60)

class LiveTrader:
    def __init__(self, ticker: str, paper_mode: bool = False):
        self.ticker_input = ticker.upper()
        self.angel_symbol = f"{self.ticker_input}-EQ" if not self.ticker_input.endswith("-EQ") else self.ticker_input
        self.angel_token = get_token_info(self.ticker_input)

        if not self.angel_token:
            console.print(f"[bold red]CRITICAL: Could not resolve Angel One token for {self.ticker_input}[/bold red]")
            sys.exit(1)
            
        self.client = get_smartapi_client()
        if not self.client:
            console.print("[bold red]CRITICAL: Failed to connect to Angel One SmartAPI. Check .env credentials.[/bold red]")
            sys.exit(1)
            
        self.predictor = MarketPredictor()
        self.models_dir = "models/live_trader"
        self._models_loaded = False
        
        if os.path.exists(self.models_dir):
            try:
                self.predictor.load_models(self.models_dir)
                self._models_loaded = True
                console.print("[green]✔ Pre-trained models loaded from cache![/green]")
            except Exception as e:
                logger.warning(f"Could not load cached models: {e}. Will retrain.")
        
        self.paper_mode = paper_mode
        self.in_position = False
        self.entry_price = 0.0
        self.position_qty = 0
        
        # Virtual Portfolio State & Logging for Paper Trading
        self.virtual_cash = 100000.0  # Default ₹1 Lakh
        self.state_file = f"paper_state_{self.angel_symbol}.json"
        self.log_file = f"paper_trades_log_{self.angel_symbol}.csv"
        
        mode_str = "[bold magenta]PAPER TRADING SIMULATOR[/bold magenta]" if paper_mode else "[bold red]REAL LIVE TRADING[/bold red]"
        console.print(f"\n[bold green]=== Live Trader Initialized for {self.angel_symbol} [{self.angel_token}] | Mode: {mode_str} ===[/bold green]")
        
        if self.paper_mode:
            self._load_paper_state()
            
    def _load_paper_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    state = json.load(f)
                    self.virtual_cash = float(state.get("virtual_cash", 100000.0))
                    self.in_position = state.get("in_position", False)
                    self.entry_price = float(state.get("entry_price", 0.0))
                    self.position_qty = int(state.get("position_qty", 0))
                console.print("[green]✔ Resumed previous Paper Trading State![/green]")
            except Exception as e:
                logger.error(f"Failed to load paper state: {e}")
                
    def _save_paper_state(self):
        try:
            state = {
                "virtual_cash": self.virtual_cash,
                "in_position": self.in_position,
                "entry_price": self.entry_price,
                "position_qty": self.position_qty,
                "last_checked": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S IST")
            }
            with open(self.state_file, "w") as f:
                json.dump(state, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save paper state: {e}")
            
    def _log_paper_trade(self, action, price, qty, reason="SIGNAL", confidence=0.0, pnl=0.0):
        try:
            file_exists = os.path.exists(self.log_file)
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Ticker", "Action", "Price", "Quantity", "Reason", "Confidence", "Realized_PnL"])
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([timestamp, self.angel_symbol, action, f"{price:.2f}", qty, reason, f"{confidence:.2f}", f"{pnl:.2f}"])
        except Exception as e:
            logger.error(f"Failed to log paper trade: {e}")

    def get_account_info(self):
        if self.paper_mode:
            current_portfolio_value = self.virtual_cash
            if self.in_position:
                current_portfolio_value += self.position_qty * self.get_live_price()
            return {
                "cash": self.virtual_cash,
                "buying_power": self.virtual_cash,
                "portfolio_value": current_portfolio_value
            }
            
        try:
            rms = self.client.rmsLimit()
            data = rms.get('data', {})
            cash = float(data.get('net_margin', 0) or 0)
            return {
                "cash": cash,
                "portfolio_value": cash,
                "buying_power": cash
            }
        except Exception as e:
            logger.error(f"Failed to fetch account info: {e}")
            return {"cash": 0, "buying_power": 0, "portfolio_value": 0}
    
    def get_current_position(self):
        if self.paper_mode:
            if self.in_position and self.position_qty > 0:
                ltp = self.get_live_price()
                pnl_pct = (ltp - self.entry_price) / self.entry_price if self.entry_price > 0 else 0
                return {
                    "qty": self.position_qty,
                    "avg_entry_price": self.entry_price,
                    "current_price": ltp,
                    "unrealized_plpc": pnl_pct
                }
            return None
            
        try:
            res = self.client.position()
            if res and res.get('status') and res.get('data'):
                positions = res['data']
                for p in positions:
                    if p['symboltoken'] == str(self.angel_token) and int(p['netqty']) > 0:
                        self.in_position = True
                        self.position_qty = int(p['netqty'])
                        self.entry_price = float(p['netprice'])
                        ltp = float(p.get('ltp', 0))
                        pnl_pct = (ltp - self.entry_price) / self.entry_price if self.entry_price > 0 else 0
                        return {
                            "qty": self.position_qty,
                            "avg_entry_price": self.entry_price,
                            "current_price": ltp,
                            "unrealized_plpc": pnl_pct
                        }
            self.in_position = False
            self.position_qty = 0
            return None
        except Exception as e:
            logger.error(f"Failed to fetch position: {e}")
            self.in_position = False
            return None

    def get_live_price(self):
        try:
            res = self.client.ltpData("NSE", self.angel_symbol, self.angel_token)
            if res and res.get('status'):
                return float(res['data']['ltp'])
            return 0.0
        except Exception as e:
            logger.error(f"Failed to fetch LTP: {e}")
            return 0.0

    def place_buy_order(self, current_price: float, confidence: float = 0.0):
        try:
            if current_price <= 0:
                current_price = self.get_live_price()
                if current_price <= 0:
                    console.print("[red]Cannot buy: Could not determine current price.[/red]")
                    return None
                    
            account = self.get_account_info()
            available_cash = account["buying_power"]
            
            dollar_amount = available_cash * POSITION_PCT
            qty = int(dollar_amount // current_price)
            
            if qty < 1:
                console.print(f"[yellow]Insufficient buying power (Cash: ₹{available_cash:,.2f}) for 1 share at ₹{current_price:,.2f}.[/yellow]")
                return None
            
            if self.paper_mode:
                cost = qty * current_price
                self.virtual_cash -= cost
                self.in_position = True
                self.entry_price = current_price
                self.position_qty = qty
                self._save_paper_state()
                self._log_paper_trade("BUY", current_price, qty, reason="SIGNAL", confidence=confidence, pnl=0.0)
                console.print(f"[bold magenta]✔ PAPER BUY ORDER PLACED: {qty} shares of {self.angel_symbol} @ ~₹{current_price:,.2f}[/bold magenta]")
                return "PAPER_BUY_ID"

            orderparams = {
                "variety": "NORMAL",
                "tradingsymbol": self.angel_symbol,
                "symboltoken": str(self.angel_token),
                "transactiontype": "BUY",
                "exchange": "NSE",
                "ordertype": "MARKET",
                "producttype": "DELIVERY",
                "duration": "DAY",
                "price": "0",
                "squareoff": "0",
                "stoploss": "0",
                "quantity": str(qty)
            }
            
            order_id = self.client.placeOrder(orderparams)
            console.print(f"[bold green]✔ BUY ORDER PLACED: {qty} shares of {self.angel_symbol} @ ~₹{current_price:,.2f} [Order ID: {order_id}][/bold green]")
            self.in_position = True
            self.entry_price = current_price
            self.position_qty = qty
            return order_id
            
        except Exception as e:
            console.print(f"[red]Failed to place buy order: {e}[/red]")
            return None
        
    def place_sell_order(self, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            if not self.in_position or self.position_qty <= 0:
                return False
                
            if self.paper_mode:
                current_price = self.get_live_price()
                proceeds = self.position_qty * current_price
                realized_pnl = proceeds - (self.position_qty * self.entry_price)
                
                self.virtual_cash += proceeds
                self._log_paper_trade("SELL", current_price, self.position_qty, reason=reason, confidence=confidence, pnl=realized_pnl)
                
                console.print(f"[bold magenta]✔ PAPER SELL ORDER PLACED ({reason}): Sold {self.position_qty} {self.angel_symbol} @ ~₹{current_price:,.2f}[/bold magenta]")
                self.in_position = False
                self.position_qty = 0
                self.entry_price = 0.0
                self._save_paper_state()
                return True

            orderparams = {
                "variety": "NORMAL",
                "tradingsymbol": self.angel_symbol,
                "symboltoken": str(self.angel_token),
                "transactiontype": "SELL",
                "exchange": "NSE",
                "ordertype": "MARKET",
                "producttype": "DELIVERY",
                "duration": "DAY",
                "price": "0",
                "squareoff": "0",
                "stoploss": "0",
                "quantity": str(self.position_qty)
            }
            order_id = self.client.placeOrder(orderparams)
            console.print(f"[bold red]✔ SELL ORDER PLACED ({reason}): Sold {self.position_qty} {self.angel_symbol} [Order ID: {order_id}][/bold red]")
            self.in_position = False
            self.position_qty = 0
            self.entry_price = 0.0
            return True
        except Exception as e:
            console.print(f"[red]Failed to place sell order: {e}[/red]")
            return False
        
    def get_signal(self) -> dict:
        try:
            df_raw = fetch_stock_data(self.ticker_input, period="60d", interval="1h")
            if df_raw.empty:
                return {}
            
            sentiment = fetch_news_sentiment(self.ticker_input)
            df_features = add_features(df_raw, current_sentiment=sentiment, timeframe="hourly")
            
            if df_features.empty:
                return {}
            
            if not self._models_loaded:
                train_data = df_features.iloc[:-1].copy()
                if len(train_data) > 50:
                    console.print("[yellow]Training models for the first time...[/yellow]")
                    self.predictor.train_models(train_data)
                    self.predictor.save_models(self.models_dir)
                    self._models_loaded = True
                    console.print("[green]✔ Models trained and cached successfully![/green]")
                
            last_row = df_features.tail(1).copy()
            res = self.predictor.infer_live(last_row)
            return res
            
        except Exception as e:
            logger.error(f"Signal generation error: {e}")
            return {}
    
    def _print_status(self, signal: dict, account: dict, position):
        mode_prefix = "[PAPER] " if self.paper_mode else ""
        table = Table(title=f"[bold]{mode_prefix}{self.angel_symbol} Live Trader Status[/bold] | {datetime.now().strftime('%H:%M:%S')}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Cash Available", f"₹{account.get('buying_power', 0):,.2f}")
        table.add_row("Portfolio Value", f"₹{account.get('portfolio_value', 0):,.2f}")
        
        if self.in_position:
            table.add_row("Status", "[bold green]IN POSITION ✔[/bold green]")
            table.add_row("Entry Price", f"₹{self.entry_price:,.2f}")
            table.add_row("Qty Held", f"{self.position_qty} shares")
            if position and "unrealized_plpc" in position:
                pnl = position["unrealized_plpc"] * 100
                color = "green" if pnl >= 0 else "red"
                table.add_row("Unrealized PnL", f"[{color}]{pnl:+.2f}%[/{color}]")
        else:
            table.add_row("Status", "[bold yellow]WAITING FOR SIGNAL...[/bold yellow]")
            
        ensemble = signal.get("Ensemble Voter", {})
        vote = ensemble.get("prediction", "N/A")
        conf = ensemble.get("confidence", 0)
        vote_str = "[bold green]BULLISH 🔼[/bold green]" if vote == 1 else "[bold red]BEARISH 🔽[/bold red]" if vote == 0 else "N/A"
        table.add_row("Ensemble Signal", vote_str)
        table.add_row("Confidence", f"{conf*100:.1f}%")
        
        console.print(table)
    
    def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Live Trading Loop for {self.angel_symbol}...[/bold blue]")
        if self.paper_mode:
            console.print("[bold magenta]⚠ OPERATING IN PAPER TRADING (SIMULATION) MODE ⚠[/bold magenta]")
            console.print(f"[dim]Tracking local state in {self.state_file} and logs in {self.log_file}[/dim]")
        console.print("[dim italic]Press Ctrl+C to stop the bot at any time.[/dim italic]\n")
        
        while True:
            try:
                account = self.get_account_info()
                position = self.get_current_position()
                
                # We need ensemble confidence to pass into place_sell_order if it triggers
                signal = self.get_signal() if not self.in_position else {}
                ensemble = signal.get("Ensemble Voter", {})
                is_bullish = ensemble.get("prediction", 0) == 1
                is_confident = ensemble.get("is_confident", False)
                conf_val = ensemble.get("confidence", 0.0)
                
                if self.in_position and position:
                    unrealized_pct = float(position.get("unrealized_plpc", 0))
                    
                    if unrealized_pct >= PROFIT_TARGET_PCT:
                        console.print(f"[bold green]🎯 PROFIT TARGET HIT! Return: {unrealized_pct*100:+.2f}%[/bold green]")
                        self.place_sell_order(reason="PROFIT TARGET", confidence=conf_val)
                    elif unrealized_pct <= -STOP_LOSS_PCT:
                        console.print(f"[bold red]🛑 STOP LOSS TRIGGERED! Return: {unrealized_pct*100:+.2f}%[/bold red]")
                        self.place_sell_order(reason="STOP LOSS", confidence=conf_val)
                
                if not self.in_position:
                    if is_market_open() or run_once:
                        current_price = self.get_live_price()
                        self._print_status(signal, account, position)
                        
                        if is_bullish and is_confident:
                            console.print(f"[bold green]🚀 HIGHLY CONFIDENT BULLISH SIGNAL — Placing Buy Order![/bold green]")
                            self.place_buy_order(current_price, confidence=conf_val)
                        else:
                            console.print("[dim]Signal not confident enough. Standing by...[/dim]")
                    else:
                        console.print("[bold yellow]🌙 Market is closed. Standing by.[/bold yellow]")
                else:
                    self._print_status({}, account, position)
                
                if run_once:
                    if self.paper_mode:
                        self._save_paper_state()
                    console.print("\n[bold green]✅ CRON RUN COMPLETE. Exiting Script.[/bold green]")
                    break
                    
                if is_market_open():
                    console.print(f"\n[dim]Market is open. Next evaluation in {CHECK_INTERVAL_SECONDS // 60} minutes...[/dim]\n")
                    time.sleep(CHECK_INTERVAL_SECONDS)
                else:
                    secs = seconds_until_next_open()
                    hours = secs // 3600
                    mins  = (secs % 3600) // 60
                    console.print(f"\n[bold yellow]🌙 Market is closed. Bot sleeping for {hours}h {mins}m until next NSE open.[/bold yellow]")
                    time.sleep(secs)
                
            except KeyboardInterrupt:
                console.print("\n[bold red]Bot stopped by user.[/bold red]")
                break
            except Exception as e:
                logger.error(f"Unexpected error in main loop: {e}")
                if run_once:
                    break
                console.print(f"[red]Error: {e}. Retrying in 60 seconds...[/red]")
                time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Angel One AI Trading Bot")
    parser.add_argument("--ticker", type=str, default="RELIANCE", help="Stock ticker to trade on NSE")
    parser.add_argument("--paper", action="store_true", help="Run in paper trading simulator mode (uses ₹1,00,000 virtual cash)")
    parser.add_argument("--cron", action="store_true", help="Run the bot once and immediately exit (Useful for GitHub Actions)")
    args = parser.parse_args()
    
    trader = LiveTrader(args.ticker, paper_mode=args.paper)
    trader.run(run_once=args.cron)
