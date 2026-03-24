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

DEFAULT_CHECK_INTERVAL_SECONDS = 900  # 15 minutes
POSITION_PCT = 0.95
PROFIT_TARGET_PCT = 0.015
STOP_LOSS_PCT = 0.010
TRAILING_STOP_ACTIVATION_PCT = 0.010  # 1.0% profit triggers trailing stop
TRAILING_STOP_CALLBACK_PCT = 0.005    # 0.5% drop from high triggers exit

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
    def __init__(self, tickers: list, paper_mode: bool = False):
        # Normalize tickers: INFOSYS -> INFY for Angel One
        normalized_tickers = []
        for t in tickers:
            t_up = t.strip().upper()
            if t_up == "INFOSYS":
                normalized_tickers.append("INFY")
            else:
                normalized_tickers.append(t_up)
                
        self.tickers = normalized_tickers
        self.angel_info = {}
        self.interval = "15m"
        self.check_interval = DEFAULT_CHECK_INTERVAL_SECONDS
        
        for t in self.tickers:
            asym = f"{t}-EQ" if not t.endswith("-EQ") else t
            atoken = get_token_info(t)
            if atoken:
                self.angel_info[t] = {"symbol": asym, "token": atoken}
            else:
                logger.warning(f"Could not resolve Angel One token for {t}. Skipping.")
        
        if not self.angel_info:
            console.print("[bold red]CRITICAL: Could not resolve tokens for ANY of the provided tickers.[/bold red]")
            sys.exit(1)
            
        self.client = get_smartapi_client()
        if not self.client:
            console.print("[bold red]CRITICAL: Failed to connect to Angel One SmartAPI. Check .env credentials.[/bold red]")
            sys.exit(1)
            
        self.predictor = MarketPredictor(params={"ticker": ",".join(tickers), "skip_dl": True})
        self.models_dir = "models/live_trader"
        self._models_loaded = False
        
        # Check if retraining is needed (Model age > 7 days)
        self._check_retrain_needed()
        
        if os.path.exists(self.models_dir) and self._models_loaded: # Only attempt to load if not marked for retraining
            try:
                self.predictor.load_models(self.models_dir)
                self._models_loaded = True
                console.print("[green]✔ Pre-trained models loaded from cache![/green]")
            except Exception as e:
                logger.warning(f"Could not load cached models: {e}. Will retrain.")
        
        self.paper_mode = paper_mode
        # Portfolio-wide state
        self.virtual_cash = 100000.0
        self.positions = {}  # {ticker: {"qty": q, "entry_price": p, "symbol": s, "token": t}}
        
        self.state_file = "paper_portfolio_state.json"
        self.log_file = "paper_portfolio_trades.csv"
        self.shadow_log_file = "logs/shadow_trades.csv"
        os.makedirs("logs", exist_ok=True)
        
        mode_str = "[bold magenta]PORTFOLIO SCANNER (PAPER)[/bold magenta]" if paper_mode else "[bold red]PORTFOLIO RUNNER (LIVE)[/bold red]"
        console.print(f"\n[bold green]=== Live Trader Initialized for {', '.join(self.angel_info.keys())} | Mode: {mode_str} ===[/bold green]")
        
        if self.paper_mode:
            self._load_paper_state()
            
        # Shadow Portfolio (Always active for tracking accuracy)
        self.shadow_cash = 1000000.0
        self.shadow_positions = {}
        self.shadow_state_file = "shadow_portfolio_state.json"
        self.shadow_log_file = "logs/shadow_results.csv"
        self._load_shadow_state()
            
    def _check_retrain_needed(self):
        """Checks if models are older than 7 days and forces retraining if so."""
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            mtime = os.path.getmtime(scaler_path)
            last_train = datetime.fromtimestamp(mtime)
            age_days = (datetime.now() - last_train).days
            if age_days >= 7:
                logger.info(f"Models are {age_days} days old. Forcing weekly retrain...")
                self._models_loaded = False
                # Optionally clear models to be sure
                # import shutil
                # if os.path.exists(self.models_dir): shutil.rmtree(self.models_dir)
            else:
                logger.info(f"Models are {age_days} days old. (Threshold: 7 days)")
        else:
            logger.info("No existing models found. Initial training will be triggered.")

    def _load_paper_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    state = json.load(f)
                    self.virtual_cash = float(state.get("virtual_cash", 100000.0))
                    self.positions = state.get("positions", {})
                console.print("[green]✔ Resumed previous Paper Portfolio State![/green]")
            except Exception as e:
                logger.error(f"Failed to load paper state: {e}")
                
    def _save_paper_state(self):
        try:
            state = {
                "virtual_cash": self.virtual_cash,
                "positions": self.positions,
                "last_checked": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S IST")
            }
            with open(self.state_file, "w") as f:
                json.dump(state, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save paper state: {e}")
            
    def _log_paper_trade(self, ticker, action, price, qty, reason="SIGNAL", confidence=0.0, pnl=0.0):
        try:
            file_exists = os.path.exists(self.log_file)
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Ticker", "Action", "Price", "Quantity", "Reason", "Confidence", "Realized_PnL"])
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([timestamp, ticker, action, f"{price:.2f}", qty, reason, f"{confidence:.2f}", f"{pnl:.2f}"])
        except Exception as e:
            logger.error(f"Failed to log paper trade: {e}")

    def _load_shadow_state(self):
        if os.path.exists(self.shadow_state_file):
            try:
                with open(self.shadow_state_file, "r") as f:
                    state = json.load(f)
                    self.shadow_cash = float(state.get("shadow_cash", 1000000.0))
                    self.shadow_positions = state.get("shadow_positions", {})
            except Exception as e:
                logger.error(f"Failed to load shadow state: {e}")
                
    def _save_shadow_state(self):
        try:
            state = {
                "shadow_cash": self.shadow_cash,
                "shadow_positions": self.shadow_positions,
                "last_updated": datetime.now(ET_TZ).strftime("%Y-%m-%d %H:%M:%S IST")
            }
            with open(self.shadow_state_file, "w") as f:
                json.dump(state, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save shadow state: {e}")

    def _log_shadow_result(self, ticker, action, price, qty, reason="SIGNAL", confidence=0.0, pnl=0.0):
        try:
            os.makedirs("logs", exist_ok=True)
            file_exists = os.path.exists(self.shadow_log_file)
            with open(self.shadow_log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Ticker", "Action", "Price", "Quantity", "Reason", "Confidence", "Shadow_PnL"])
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([timestamp, ticker, action, f"{price:.2f}", qty, reason, f"{confidence:.2f}", f"{pnl:.2f}"])
        except Exception as e:
            logger.error(f"Failed to log shadow result: {e}")

    def _execute_shadow_buy(self, ticker, price, confidence):
        if ticker in self.shadow_positions: return
        
        qty = 100 # Standardizing shadow size for easier comparison
        cost = qty * price
        
        self.shadow_cash -= cost
        self.shadow_positions[ticker] = {
            "type": "LONG",
            "qty": qty,
            "entry_price": price,
            "best_price": price, # High water mark for trailing stop
            "entry_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence
        }
        self._save_shadow_state()
        self._log_shadow_result(ticker, "SHADOW_BUY", price, qty, reason="SHADOW_SIGNAL", confidence=confidence)
        console.print(f"[dim blue]👻 SHADOW BUY: {ticker} @ ₹{price:,.2f} (Conf: {confidence*100:.1f}%)[/dim blue]")

    def _execute_shadow_short(self, ticker, price, confidence):
        if ticker in self.shadow_positions: return
        
        qty = 100
        proceeds = qty * price
        
        self.shadow_cash += proceeds
        self.shadow_positions[ticker] = {
            "type": "SHORT",
            "qty": qty,
            "entry_price": price,
            "best_price": price, # Low water mark for trailing stop
            "entry_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence
        }
        self._save_shadow_state()
        self._log_shadow_result(ticker, "SHADOW_SHORT", price, qty, reason="SHADOW_SIGNAL", confidence=confidence)
        console.print(f"[dim blue]👻 SHADOW SHORT: {ticker} @ ₹{price:,.2f} (Conf: {confidence*100:.1f}%)[/dim blue]")

    def _execute_shadow_sell(self, ticker, price, reason="SIGNAL"):
        if ticker not in self.shadow_positions: return
        
        pos = self.shadow_positions[ticker]
        qty = pos["qty"]
        pos_type = pos.get("type", "LONG")
        
        if pos_type == "LONG":
            proceeds = qty * price
            realized_pnl = proceeds - (qty * pos["entry_price"])
            self.shadow_cash += proceeds
            action_str = "SHADOW_EXIT_LONG"
        else:
            cost = qty * price
            realized_pnl = (qty * pos["entry_price"]) - cost
            self.shadow_cash -= cost
            action_str = "SHADOW_EXIT_SHORT"
        
        self._log_shadow_result(ticker, action_str, price, qty, reason=reason, confidence=pos["confidence"], pnl=realized_pnl)
        
        del self.shadow_positions[ticker]
        self._save_shadow_state()
        console.print(f"[dim blue]👻 {action_str} ({reason}): {ticker} @ ₹{price:,.2f} [PnL: {realized_pnl:+.2f}][/dim blue]")

    def _update_shadow_positions(self):
        """Monitors and exits shadow trades based on profit targets, stop losses, and trailing stops."""
        for ticker in list(self.shadow_positions.keys()):
            current_price = self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.shadow_positions[ticker]
            entry_price = pos["entry_price"]
            if "best_price" not in pos:
                pos["best_price"] = entry_price
            best_price = pos["best_price"]
            pos_type = pos.get("type", "LONG")
            
            # 1. Update Best Price (High Water Mark)
            if pos_type == "LONG":
                if current_price > best_price:
                    pos["best_price"] = current_price
                    best_price = current_price
            else: # SHORT
                if current_price < best_price:
                    pos["best_price"] = current_price
                    best_price = current_price
            
            # 2. Calculate Returns
            pnl_pct = (current_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - current_price) / entry_price
            best_pnl_pct = (best_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - best_price) / entry_price
            
            # 3. Check Trailing Stop
            # If we've hit activation threshold, check for callback (pullback from best price)
            if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                callback_pct = (best_price - current_price) / best_price if pos_type == "LONG" else (current_price - best_price) / best_price
                if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                    self._execute_shadow_sell(ticker, current_price, reason="TRAILING STOP")
                    continue

            # 4. Check Hard Profit Target & Stop Loss
            if pnl_pct >= PROFIT_TARGET_PCT:
                self._execute_shadow_sell(ticker, current_price, reason="PROFIT TARGET")
            elif pnl_pct <= -STOP_LOSS_PCT:
                self._execute_shadow_sell(ticker, current_price, reason="STOP LOSS")
            
            # Save updated best_price
            self._save_shadow_state()

    def _log_shadow_trade(self, ticker, signal_data):
        """Logs every signal generated by the AI, regardless of confidence."""
        try:
            file_exists = os.path.exists(self.shadow_log_file)
            with open(self.shadow_log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Ticker", "Prediction", "Confidence", "Is_Confident", "Vote_Split"])
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ensemble = signal_data.get("Ensemble Voter", {})
                writer.writerow([
                    timestamp, 
                    ticker, 
                    ensemble.get("prediction", "N/A"), 
                    f"{ensemble.get('confidence', 0):.4f}", 
                    ensemble.get("is_confident", False),
                    ensemble.get("vote_split", "N/A")
                ])
        except Exception as e:
            logger.error(f"Failed to log shadow trade: {e}")

    def get_account_info(self):
        if self.paper_mode:
            current_portfolio_value = self.virtual_cash
            for t, pos in self.positions.items():
                ltp = self.get_live_price(t)
                current_portfolio_value += pos["qty"] * ltp
            return {
                "cash": self.virtual_cash,
                "buying_power": self.virtual_cash,
                "portfolio_value": current_portfolio_value
            }
            
        try:
            rms = self.client.rmsLimit()
            data = rms.get('data', {})
            cash = float(data.get('net_margin', 0) or 0)
            # In live mode, simple portfolio value = cash + holdings (simplified)
            return {
                "cash": cash,
                "portfolio_value": cash,
                "buying_power": cash
            }
        except Exception as e:
            logger.error(f"Failed to fetch account info: {e}")
            return {"cash": 0, "buying_power": 0, "portfolio_value": 0}
    
    def get_current_position(self, ticker: str):
        if self.paper_mode:
            pos = self.positions.get(ticker)
            if pos:
                ltp = self.get_live_price(ticker)
                entry_price = pos["entry_price"]
                pnl_pct = (ltp - entry_price) / entry_price if entry_price > 0 else 0
                return {
                    "qty": pos["qty"],
                    "avg_entry_price": entry_price,
                    "current_price": ltp,
                    "unrealized_plpc": pnl_pct
                }
            return None
            
        try:
            res = self.client.position()
            if res and res.get('status') and res.get('data'):
                positions = res['data']
                atoken = self.angel_info[ticker]["token"]
                for p in positions:
                    if p['symboltoken'] == str(atoken) and int(p['netqty']) > 0:
                        ltp = float(p.get('ltp', 0))
                        entry_price = float(p['netprice'])
                        pnl_pct = (ltp - entry_price) / entry_price if entry_price > 0 else 0
                        return {
                            "qty": int(p['netqty']),
                            "avg_entry_price": entry_price,
                            "current_price": ltp,
                            "unrealized_plpc": pnl_pct
                        }
            return None
        except Exception as e:
            logger.error(f"Failed to fetch position for {ticker}: {e}")
            return None

    def get_live_price(self, ticker: str):
        try:
            info = self.angel_info.get(ticker)
            if not info: return 0.0
            res = self.client.ltpData("NSE", info["symbol"], info["token"])
            if res and res.get('status'):
                return float(res['data']['ltp'])
            return 0.0
        except Exception as e:
            logger.error(f"Failed to fetch LTP for {ticker}: {e}")
            return 0.0

    def place_buy_order(self, ticker: str, current_price: float, confidence: float = 0.0):
        try:
            info = self.angel_info.get(ticker)
            if not info: return None

            if current_price <= 0:
                current_price = self.get_live_price(ticker)
                if current_price <= 0:
                    console.print(f"[red]Cannot buy {ticker}: Could not determine current price.[/red]")
                    return None
                    
            account = self.get_account_info()
            available_cash = account["buying_power"]
            
            # Dynamic Sizing Logic:
            # Allocate more if confidence is higher.
            # Example: 0.8 conf -> 40% of cash, 0.6 conf -> 10% of cash.
            # Formula: (confidence - 0.5) * 2 * Max_Allocation
            max_alloc = 0.5 # Max 50% of available cash per trade
            allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
            
            dollar_amount = available_cash * allocation_pct
            qty = int(dollar_amount // current_price)
            
            if qty < 1:
                console.print(f"[yellow]Insufficient buying power for {ticker} (Allocation: ₹{dollar_amount:,.2f}) at ₹{current_price:,.2f}.[/yellow]")
                return None
            
            if self.paper_mode:
                cost = qty * current_price
                self.virtual_cash -= cost
                self.positions[ticker] = {
                    "qty": qty,
                    "entry_price": current_price,
                    "best_price": current_price, # High water mark for trailing stop
                    "symbol": info["symbol"],
                    "token": info["token"]
                }
                self._save_paper_state()
                self._log_paper_trade(ticker, "BUY", current_price, qty, reason="SIGNAL", confidence=confidence, pnl=0.0)
                console.print(f"[bold magenta]✔ PAPER BUY: {qty} {ticker} @ ~₹{current_price:,.2f} [Conf: {confidence*100:.1f}%][/bold magenta]")
                return f"PAPER_BUY_{ticker}"

            orderparams = {
                "variety": "NORMAL",
                "tradingsymbol": info["symbol"],
                "symboltoken": str(info["token"]),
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
            console.print(f"[bold green]✔ BUY ORDER: {qty} {ticker} @ ~₹{current_price:,.2f} [ID: {order_id}][/bold green]")
            return order_id
            
        except Exception as e:
            console.print(f"[red]Failed to place buy order for {ticker}: {e}[/red]")
            return None
        
    def place_sell_order(self, ticker: str, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            info = self.angel_info.get(ticker)
            if not info: return False

            pos = self.get_current_position(ticker)
            if not pos or pos["qty"] <= 0:
                return False
                
            qty = pos["qty"]
            entry_price = pos["avg_entry_price"]

            if self.paper_mode:
                current_price = self.get_live_price(ticker)
                proceeds = qty * current_price
                realized_pnl = proceeds - (qty * entry_price)
                
                self.virtual_cash += proceeds
                self._log_paper_trade(ticker, "SELL", current_price, qty, reason=reason, confidence=confidence, pnl=realized_pnl)
                
                console.print(f"[bold magenta]✔ PAPER SELL ({reason}): {qty} {ticker} @ ~₹{current_price:,.2f} [PnL: {realized_pnl:+.2f}][/bold magenta]")
                if ticker in self.positions:
                    del self.positions[ticker]
                self._save_paper_state()
                return True

            orderparams = {
                "variety": "NORMAL",
                "tradingsymbol": info["symbol"],
                "symboltoken": str(info["token"]),
                "transactiontype": "SELL",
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
            console.print(f"[bold red]✔ SELL ORDER ({reason}): {qty} {ticker} [ID: {order_id}][/bold red]")
            return True
        except Exception as e:
            console.print(f"[red]Failed to place sell order for {ticker}: {e}[/red]")
            return False
        
    def get_signal(self, ticker: str) -> dict:
        try:
            # yfinance/SmartAPI constraints: 15m data only available for last 60d
            period = "100d"
            if self.interval in ["1m", "5m"]: period = "7d"
            elif self.interval in ["15m", "30m"]: period = "50d"
            
            df_raw = fetch_stock_data(ticker, period=period, interval=self.interval)
            if df_raw.empty:
                return {}
            
            sentiment = fetch_news_sentiment(ticker)
            df_features = add_features(df_raw, current_sentiment=sentiment, timeframe="hourly", training=False)
            
            if df_features.empty:
                return {}
            
            if not self._models_loaded:
                # For the initial training, we need more data to ensure we have both classes (0 and 1)
                console.print(f"[yellow]Training models for {ticker} (First run)...[/yellow]")
                df_train_raw = fetch_stock_data(ticker, period="365d", interval=self.interval)
                df_train_features = add_features(df_train_raw, current_sentiment=sentiment, timeframe="hourly", training=True)
                
                if not df_train_features.empty and len(df_train_features) > 50:
                    self.predictor.train_models(df_train_features)
                    self.predictor.save_models(self.models_dir)
                    self._models_loaded = True
                    console.print(f"[green]✔ Models trained successfully for {ticker}![/green]")
                else:
                    logger.warning(f"Insufficient training data for {ticker} even with 365d lookback.")
                
            last_row = df_features.tail(1).copy()
            res = self.predictor.infer_live(last_row)
            return res
            
        except Exception as e:
            logger.error(f"Signal generation error for {ticker}: {e}")
            return {}
    
    def _print_status(self, all_signals: dict, account: dict):
        mode_prefix = "[PORTFOLIO] " if self.paper_mode else ""
        table = Table(title=f"[bold]{mode_prefix}Live Portfolio Status[/bold] | {datetime.now(ET_TZ).strftime('%H:%M:%S')}")
        table.add_column("Ticker", style="cyan")
        table.add_column("Position", style="white")
        table.add_column("Price", style="white")
        table.add_column("Signal", style="white")
        table.add_column("Conf", style="white")
        table.add_column("PnL%", style="white")
        
        for ticker in self.tickers:
            pos = self.get_current_position(ticker)
            ltp = self.get_live_price(ticker)
            signal = all_signals.get(ticker, {})
            ensemble = signal.get("Ensemble Voter", {})
            vote = ensemble.get("prediction", "N/A")
            conf = ensemble.get("confidence", 0)
            
            # Position Cell
            pos_str = "[dim]-[/dim]"
            pnl_str = "[dim]-[/dim]"
            if pos:
                pos_str = f"[bold green]{pos['qty']}[/bold green]"
                pnl = pos.get("unrealized_plpc", 0) * 100
                color = "green" if pnl >= 0 else "red"
                pnl_str = f"[{color}]{pnl:+.2f}%[/{color}]"
            
            # Signal Cell
            vote_str = "[dim]N/A[/dim]"
            if vote == 1: vote_str = "[bold green]BUY 🔼[/bold green]"
            elif vote == 0: vote_str = "[bold red]SELL 🔽[/bold red]"
            
            table.add_row(
                ticker, 
                pos_str, 
                f"₹{ltp:,.2f}", 
                vote_str, 
                f"{conf*100:.1f}%", 
                pnl_str
            )
            
        console.print(table)
        
        # Shadow Portfolio Table
        if self.shadow_positions:
            shadow_table = Table(title=f"[bold blue]👻 Shadow Portfolio Status[/bold blue]")
            shadow_table.add_column("Ticker", style="cyan")
            shadow_table.add_column("Type", style="white")
            shadow_table.add_column("Entry", style="white")
            shadow_table.add_column("LTP", style="white")
            shadow_table.add_column("PnL%", style="white")
            
            for ticker, pos in self.shadow_positions.items():
                ltp = self.get_live_price(ticker)
                entry = pos["entry_price"]
                pos_type = pos.get("type", "LONG")
                pnl = ((ltp - entry) / entry if pos_type == "LONG" else (entry - ltp) / entry) * 100
                color = "green" if pnl >= 0 else "red"
                
                shadow_table.add_row(
                    ticker,
                    f"[bold]{pos_type}[/bold]",
                    f"₹{entry:,.2f}",
                    f"₹{ltp:,.2f}",
                    f"[{color}]{pnl:+.2f}%[/{color}]"
                )
            console.print(shadow_table)

        console.print(f"[bold white]Cash Available: ₹{account.get('buying_power', 0):,.2f} | Total Value: ₹{account.get('portfolio_value', 0):,.2f}[/bold white]\n")
    
    def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Portfolio Scanner for {', '.join(self.tickers)}...[/bold blue]")
        if self.paper_mode:
            console.print("[bold magenta]⚠ OPERATING IN SHARED PORTFOLIO PAPER MODE ⚠[/bold magenta]")
        
        while True:
            try:
                account = self.get_account_info()
                all_signals = {}
                
                # 1. EVALUATE ALL TICKERS
                for ticker in self.tickers:
                    pos = self.get_current_position(ticker)
                    
                    # Manage existing positions (Profit Target / Stop Loss / Trailing Stop)
                    if pos and self.paper_mode:
                        ltp = pos["current_price"]
                        entry = pos["avg_entry_price"]
                        # Get best_price from persistent state
                        repo_pos = self.positions.get(ticker, {})
                        best_price = repo_pos.get("best_price", entry)
                        
                        # Update Best Price
                        if ltp > best_price:
                            repo_pos["best_price"] = ltp
                            best_price = ltp
                            self._save_paper_state()
                            
                        unrealized_pct = float(pos.get("unrealized_plpc", 0))
                        best_pnl_pct = (best_price - entry) / entry if entry > 0 else 0
                        
                        # Check Trailing Stop
                        if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                            callback_pct = (best_price - ltp) / best_price if best_price > 0 else 0
                            if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                                console.print(f"[bold red]🎣 {ticker} TRAILING STOP TRIGGERED![/bold red]")
                                self.place_sell_order(ticker, reason="TRAILING STOP")
                                continue

                        if unrealized_pct >= PROFIT_TARGET_PCT:
                            console.print(f"[bold green]🎯 {ticker} PROFIT TARGET HIT![/bold green]")
                            self.place_sell_order(ticker, reason="PROFIT TARGET")
                        elif unrealized_pct <= -STOP_LOSS_PCT:
                            console.print(f"[bold red]🛑 {ticker} STOP LOSS TRIGGERED![/bold red]")
                            self.place_sell_order(ticker, reason="STOP LOSS")
                    
                    # Generate fresh signal
                    signal = self.get_signal(ticker)
                    if signal:
                        all_signals[ticker] = signal
                        # Log/Execute Shadow Trade for ALL signals to track accuracy in both directions
                        ensemble = signal.get("Ensemble Voter", {})
                        pred = ensemble.get("prediction")
                        price = self.get_live_price(ticker)
                        conf = ensemble.get("confidence", 0.0)
                        
                        if pred == 1:
                            self._execute_shadow_buy(ticker, price, conf)
                        elif pred == 0:
                            self._execute_shadow_short(ticker, price, conf)
                
                # Update shadow exits
                self._update_shadow_positions()
                
                # 2. PRINT DASHBOARD
                self._print_status(all_signals, account)
                
                # 3. EXECUTE NEW TRADES
                if is_market_open() or run_once:
                    # Sort candidates by confidence (descending)
                    candidates = []
                    for t, sig in all_signals.items():
                        ensemble = sig.get("Ensemble Voter", {})
                        if ensemble.get("prediction") == 1 and ensemble.get("is_confident"):
                            candidates.append((t, ensemble.get("confidence", 0.0)))
                    
                    candidates.sort(key=lambda x: x[1], reverse=True)
                    
                    for ticker, conf in candidates:
                        # Check if we already have a position
                        if not self.get_current_position(ticker):
                            console.print(f"[bold green]🚀 Signal Detected for {ticker} (Conf: {conf*100:.1f}%) — Evaluating trade...[/bold green]")
                            self.place_buy_order(ticker, current_price=0.0, confidence=conf)
                            # Update account info after each buy to reflect reduced cash
                            account = self.get_account_info()
                
                if run_once:
                    if self.paper_mode:
                        self._save_paper_state()
                    console.print("\n[bold green]✅ PORTFOLIO SCAN COMPLETE. Exiting.[/bold green]")
                    break
                    
                # 4. SLEEP
                if is_market_open():
                    console.print(f"\n[dim]Market Open. Sleeping {self.check_interval // 60}m...[/dim]\n")
                    time.sleep(self.check_interval)
                else:
                    secs = seconds_until_next_open()
                    console.print(f"\n[bold yellow]🌙 Market closed. Bot sleeping until next NSE open.[/bold yellow]")
                    time.sleep(secs)
                
            except KeyboardInterrupt:
                console.print("\n[bold red]Bot stopped by user.[/bold red]")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                if run_once: break
                time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Stock AI Trading Bot")
    parser.add_argument("--tickers", type=str, default="RELIANCE", 
                        help="Comma-separated stock tickers (e.g. RELIANCE,HDFCBANK,TCS)")
    parser.add_argument("--paper", action="store_true", help="Run in paper trading mode")
    parser.add_argument("--cron", action="store_true", help="Run once and exit")
    parser.add_argument("--threshold", type=float, help="Override confidence threshold (0.5 to 1.0)")
    parser.add_argument("--frequency", type=int, help="Check frequency in minutes (default: 60)")
    parser.add_argument("--interval", type=str, help="Data interval (1m, 5m, 15m, 1h, 1d)")
    args = parser.parse_args()
    
    ticker_list = [t.strip() for t in args.tickers.split(",")]
    trader = LiveTrader(ticker_list, paper_mode=args.paper)
    
    if args.frequency:
        trader.check_interval = args.frequency * 60
        console.print(f"[yellow]⏰ Check Frequency set to: {args.frequency} minutes[/yellow]")
        
    if args.interval:
        trader.interval = args.interval
        console.print(f"[yellow]📊 Data Interval set to: {args.interval}[/yellow]")
    elif args.frequency and args.frequency < 60:
        # Auto-adjust interval if frequency is high but no interval specified
        if args.frequency <= 1: trader.interval = "1m"
        elif args.frequency <= 5: trader.interval = "5m"
        elif args.frequency <= 15: trader.interval = "15m"
        elif args.frequency <= 30: trader.interval = "30m"
        console.print(f"[yellow]ℹ Auto-adjusted Data Interval to: {trader.interval}[/yellow]")

    if args.threshold:
        trader.predictor.confidence_threshold = args.threshold
        console.print(f"[yellow]⚠ Confidence Threshold Overridden to: {args.threshold*100:.1f}%[/yellow]")
    
    trader.run(run_once=args.cron)
