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

# Resolve Mac-specific segmentation faults for scientific libraries (Must be before any imports like pandas/numpy)
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
import asyncio
import time
import json
import random
import csv
import logging
import argparse
import numpy as np
from datetime import datetime, timedelta
import pytz

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.data_fetcher import fetch_stock_data, fetch_news_sentiment
from src.feature_engineering import add_features
from src.models import MarketPredictor
from src.database.db_manager import DBManager
from src.notifications import telegram_bot
from src.utils import get_smartapi_client, get_token_info, get_now_ist

load_dotenv()

import logging.handlers
import signal

console = Console()
# Setup Rotating Log Handler (5MB per file, 3 backups)
log_file = "bot.log"
handler = logging.handlers.RotatingFileHandler(log_file, maxBytes=5*1024*1024, backupCount=3)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)
# Also add stream handler for console visibility
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

DEFAULT_CHECK_INTERVAL_SECONDS = 120  # 2 minutes (Optimized to reduce slippage)
POSITION_PCT = 0.95
PROFIT_TARGET_PCT = 0.015
STOP_LOSS_PCT = 0.015  # Increased to 1.5% as requested
TRAILING_STOP_ACTIVATION_PCT = 0.010  # 1.0% profit triggers trailing stop
TRAILING_STOP_CALLBACK_PCT = 0.005    # 0.5% drop from high triggers exit


# Trading Parameters

ET_TZ = pytz.timezone("Asia/Kolkata")
MARKET_OPEN_HOUR  = 9
MARKET_OPEN_MIN   = 15
MARKET_CLOSE_HOUR = 15
MARKET_CLOSE_MIN  = 30

from src.utils import is_market_holiday

def is_market_open() -> bool:
    now_et = get_now_ist()
    # Check weekends and NSE holidays
    if now_et.weekday() >= 5 or is_market_holiday():
        return False
    market_open  = now_et.replace(hour=MARKET_OPEN_HOUR,  minute=MARKET_OPEN_MIN,  second=0, microsecond=0)
    market_close = now_et.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0, microsecond=0)
    return market_open <= now_et < market_close

def seconds_until_next_open() -> int:
    now_et = get_now_ist()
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
        # 1. Improved Ticker Normalization (Hardness: Multi-variant mapping)
        self.ticker_map = {
            "INFOSYS": "INFY",
            "TATA MOTORS": "TATAMOTORS",
            "TATAMOTORS": "TATAMOTORS",
            "M&M": "M&M",
            "M&M-EQ": "M&M",
            "L&T": "LT",
            "LT-EQ": "LT"
        }
        
        normalized_tickers = []
        for t in tickers:
            t_clean = t.strip().upper()
            mapped = self.ticker_map.get(t_clean, t_clean)
            normalized_tickers.append(mapped)
                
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
        self.virtual_cash = 100000.0 if paper_mode else 0.0
        self.shadow_cash = 100000.0
        self.positions = {}
        self.shadow_positions = {}
        self.running = True
        self.market_was_open = False
        self.last_hourly_summary_time = None 
        self.last_heartbeat_date = None # Track daily morning heartbeat
        
        self.db = DBManager()
        self.state_file = "paper_portfolio_state.json"
        self.log_file = "paper_portfolio_trades.csv"
        self.shadow_log_file = "logs/shadow_trades.csv"
        os.makedirs("logs", exist_ok=True)
        
        mode_str = "[bold magenta]PORTFOLIO SCANNER (PAPER)[/bold magenta]" if paper_mode else "[bold red]PORTFOLIO RUNNER (LIVE)[/bold red]"
        console.print(f"\n[bold green]=== Live Trader Initialized for {', '.join(self.angel_info.keys())} | Mode: {mode_str} ===[/bold green]")
        
        if self.paper_mode:
            self._load_paper_state()
            
        # Shadow Portfolio (Always active for tracking accuracy)
        self.shadow_cash = 100000.0
        self.shadow_positions = {}
        self.shadow_state_file = "shadow_portfolio_state.json"
        self.shadow_log_file = "logs/shadow_results.csv"
        self._load_shadow_state()
        self.semaphore = asyncio.Semaphore(1)  # Serialized for Stability (Mastery Step 2)
        self.model_lock = asyncio.Lock()       # Lock for shared model training
        self.db = DBManager()                  # Mastery Step 2: Database Manager
        self.market_was_open = False           # State tracking for end-of-day reports
        self.running = True                    # Running flag for graceful shutdown
        self.shutdown_event = asyncio.Event()  # Event to interrupt sleeps
        self._setup_signal_handlers()          # Mastery Step 2.1: Graceful Shutdown
        
        # 4. PRE-LOAD MODELS (Mastery: Persistent state)
        self._models_loaded = False
        try:
            if os.path.exists(os.path.join(self.models_dir, "scaler.pkl")):
                self.predictor.load_models(self.models_dir)
                self._models_loaded = True
                console.print(f"[green]✔ Persistent Models Loaded from {self.models_dir}[/green]")
            else:
                console.print(f"[yellow]ℹ No existing models found in {self.models_dir}. Will train on first scan.[/yellow]")
        except Exception as e:
            logger.warning(f"Failed to pre-load models: {e}")
            
    def _setup_signal_handlers(self):
        """Registers signal handlers for graceful shutdown."""
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(self._shutdown(s)))
        except (NotImplementedError, RuntimeError):
            # Happens on Windows or if no loop is running yet
            pass

    async def _shutdown(self, sig):
        """Saves final state and stops the main loop."""
        logger.info(f"🛑 Received signal {sig.name}. Shutting down gracefully...")
        self.running = False
        self.shutdown_event.set() # Wake up from any interruptible sleeps
        self._save_paper_state()
        self._save_shadow_state()
        logger.info("✔ Final states flushed to disk. Bot will stop on next cycle.")

    async def _interruptible_sleep(self, seconds):
        """Sleeps for a duration or until shutdown is triggered."""
        try:
            await asyncio.wait_for(self.shutdown_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass # Normal timeout reached

    def _check_retrain_needed(self):
        """Checks if models are older than 7 days and forces retraining if so."""
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            mtime = os.path.getmtime(scaler_path)
            last_train = datetime.fromtimestamp(mtime, tz=ET_TZ)
            age_days = (get_now_ist() - last_train).days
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
                "last_checked": get_now_ist().strftime("%Y-%m-%d %H:%M:%S %Z")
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
                
                timestamp = get_now_ist().strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([timestamp, ticker, action, f"{price:.2f}", qty, reason, f"{confidence:.2f}", f"{pnl:.2f}"])
        except Exception as e:
            logger.error(f"Failed to log paper trade: {e}")

    def _load_shadow_state(self):
        if os.path.exists(self.shadow_state_file):
            try:
                with open(self.shadow_state_file, "r") as f:
                    state = json.load(f)
                    self.shadow_cash = float(state.get("shadow_cash", 100000.0))
                    self.shadow_positions = state.get("shadow_positions", {})
            except Exception as e:
                logger.error(f"Failed to load shadow state: {e}")
                
    def _save_shadow_state(self):
        try:
            state = {
                "shadow_cash": self.shadow_cash,
                "shadow_positions": self.shadow_positions,
                "last_updated": get_now_ist().strftime("%Y-%m-%d %H:%M:%S %Z")
            }
            with open(self.shadow_state_file, "w") as f:
                json.dump(state, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save shadow state: {e}")

    async def _load_states_from_db(self):
        """Mastery Step 2: Recovers portfolio and trade states from PostgreSQL."""
        try:
            # 1. Load Paper Portfolio
            paper_bal = await self.db.get_latest_balance("PAPER")
            if paper_bal is not None:
                self.virtual_cash = paper_bal
            else:
                # Initialize first record if new DB
                await self.db.log_portfolio_state(self.virtual_cash, self.virtual_cash, 0.0, "PAPER")
                
            paper_trades = await self.db.get_active_trades("PAPER")
            self.positions = {}
            for t in paper_trades:
                self.positions[t['symbol']] = {
                    "id": t['id'],
                    "qty": t['qty'],
                    "entry_price": t['entry_price'],
                    "type": t['type'],
                    "sl": t['stop_loss'],
                    "tp": t['take_profit']
                }
            
            # 2. Load Shadow Portfolio
            shadow_bal = await self.db.get_latest_balance("SHADOW")
            if shadow_bal is not None:
                self.shadow_cash = shadow_bal
            else:
                await self.db.log_portfolio_state(self.shadow_cash, self.shadow_cash, 0.0, "SHADOW")
                
            shadow_trades = await self.db.get_active_trades("SHADOW")
            self.shadow_positions = {}
            for t in shadow_trades:
                self.shadow_positions[t['symbol']] = {
                    "id": t['id'],
                    "qty": t['qty'],
                    "entry_price": t['entry_price'],
                    "type": t['type'],
                    "best_price": t['entry_price'] # Simple tracking
                }
            
            console.print(f"[green]✔ Recovery Complete: Loaded {len(self.positions)} Paper and {len(self.shadow_positions)} Shadow positions from DB.[/green]")
        except Exception as e:
            logger.error(f"Failed to load state from DB: {e}")

    async def _calculate_shadow_equity(self):
        """Calculates true liquidation value: Cash + Longs - Short Costs."""
        equity = self.shadow_cash
        for t, pos in self.shadow_positions.items():
            # Use cached price if available to avoid rate limits during sizing
            price = pos.get('ltp', pos['entry_price'])
            if pos.get('type', 'LONG') == 'LONG':
                equity += pos['qty'] * price
            else:
                equity -= pos['qty'] * price
        return equity

    async def _execute_shadow_buy(self, ticker: str, price: float, confidence: float):
        if ticker in self.shadow_positions: return
        
        # Shadow Dynamic Sizing (Equity-Based to prevent over-leverage)
        max_alloc = 0.5 
        equity = await self._calculate_shadow_equity()
        allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
        dollar_amount = equity * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: qty = 1
        
        cost = qty * price
        
        self.shadow_cash -= cost
        trade_id = await self.db.save_trade(ticker, "LONG", price, qty, "SHADOW")
        
        self.shadow_positions[ticker] = {
            "id": trade_id,
            "type": "LONG",
            "qty": qty,
            "entry_price": price,
            "best_price": price,
            "entry_time": get_now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence
        }
        console.print(f"[bold cyan]👻 SHADOW BUY [LONG] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold cyan]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW BUY", price, confidence, "AI SIGNAL")
        self._save_shadow_state()

    async def _execute_shadow_short(self, ticker: str, price: float, confidence: float):
        if ticker in self.shadow_positions: return
        
        # Shadow Dynamic Sizing (Equity-Based to prevent over-leverage)
        max_alloc = 0.5 
        equity = await self._calculate_shadow_equity()
        allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
        dollar_amount = equity * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: qty = 1
        
        proceeds = qty * price
        
        self.shadow_cash += proceeds
        trade_id = await self.db.save_trade(ticker, "SHORT", price, qty, "SHADOW")
        
        self.shadow_positions[ticker] = {
            "id": trade_id,
            "type": "SHORT",
            "qty": qty,
            "entry_price": price,
            "best_price": price,
            "entry_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence
        }
        console.print(f"[bold red]👻 SHADOW SHORT [SHORT] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold red]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW SHORT", price, confidence, "AI SIGNAL")
        self._save_shadow_state()

    async def _execute_shadow_sell(self, ticker: str, price: float, reason: str = "SIGNAL"):
        pos = self.shadow_positions.get(ticker)
        if not pos: return
        
        qty = pos["qty"]
        pos_type = pos.get("type", "LONG")
        
        if pos_type == "LONG":
            proceeds = qty * price
            pnl = (price - pos["entry_price"]) / pos["entry_price"] if pos["entry_price"] > 0 else 0.0
            self.shadow_cash += proceeds
        else:
            cost = qty * price
            pnl = (pos["entry_price"] - price) / pos["entry_price"] if pos["entry_price"] > 0 else 0.0
            self.shadow_cash -= cost
            
        await self.db.close_trade(pos["id"], price, pnl)
        
        del self.shadow_positions[ticker]
        console.print(f"[bold yellow]👻 SHADOW EXIT {ticker} at ₹{price:.2f} | PnL: {pnl*100:.2f}% | Reason: {reason}[/bold yellow]")
        await telegram_bot.send_trade_alert(ticker, f"SHADOW EXIT ({reason})", price, pnl)
        self._save_shadow_state()

    async def _update_shadow_positions(self, prices: dict = None):
        """Monitors and exits shadow trades based on profit targets, stop losses, and trailing stops."""
        for ticker in list(self.shadow_positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.shadow_positions[ticker]
            pos['ltp'] = current_price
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
            pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
            best_pnl_pct = (best_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - best_price) / entry_price if entry_price > 0 else 0.0
            
            # 3. Check Trailing Stop
            if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                callback_pct = (best_price - current_price) / best_price if best_price > 0 and pos_type == "LONG" else (current_price - best_price) / best_price if best_price > 0 else 0.0
                if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                    await self._execute_shadow_sell(ticker, current_price, reason="TRAILING STOP")
                    continue

            # 4. Check Hard Profit Target & Stop Loss
            if pnl_pct >= PROFIT_TARGET_PCT:
                await self._execute_shadow_sell(ticker, current_price, reason="PROFIT TARGET")
            elif pnl_pct <= -STOP_LOSS_PCT:
                await self._execute_shadow_sell(ticker, current_price, reason="STOP LOSS")

    async def _update_managed_positions(self, prices: dict = None):
        """Monitors and exits trades (Paper, Normal Live, and ROBO)."""
        for ticker in list(self.positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.positions[ticker]
            pos['ltp'] = current_price
            variety = pos.get("variety", "PAPER")
            entry_price = pos["entry_price"]
            
            # Use SL/TP from DB if available, else use defaults
            sl = pos.get("sl", entry_price * (1 - STOP_LOSS_PCT))
            tp = pos.get("tp", entry_price * (1 + PROFIT_TARGET_PCT))
            
            pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
            
            if variety == "ROBO":
                # Exchange manages ROBO. We only check if it's LIKELY closed
                # to sync our DB/state if the exchange doesn't notify us.
                if current_price <= sl or current_price >= tp:
                    reason = "STOP LOSS (Exchange)" if current_price <= sl else "PROFIT TARGET (Exchange)"
                    await self.db.close_trade(pos["id"], current_price, pnl_pct)
                    console.print(f"[bold green]✔ ROBO CLOSED ({reason}): {ticker} @ ~₹{current_price:,.2f}[/bold green]")
                    await telegram_bot.send_trade_alert(ticker, f"BO EXIT ({reason})", current_price, pnl_pct)
                    del self.positions[ticker]
                    self._save_paper_state()
            else:
                # PAPER or NORMAL - Bot manages exit with SL, TP, and Trailing Stop
                if "best_price" not in pos: pos["best_price"] = entry_price
                
                # Update Best Price
                if current_price > pos["best_price"]:
                    pos["best_price"] = current_price
                
                best_price = pos["best_price"]
                pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                best_pnl_pct = (best_price - entry_price) / entry_price if entry_price > 0 else 0.0
                
                # 1. Trailing Stop Check (New Feature Parity)
                if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                    callback_pct = (best_price - current_price) / best_price if best_price > 0 else 0.0
                    if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                        await self.place_sell_order(ticker, reason="TRAILING STOP")
                        continue

                # 2. Hard Limits
                if current_price <= sl:
                    await self.place_sell_order(ticker, reason="STOP LOSS")
                elif current_price >= tp:
                    await self.place_sell_order(ticker, reason="PROFIT TARGET")

    def _log_shadow_trade(self, ticker, signal_data):
        """Logs every signal generated by the AI, regardless of confidence."""
        try:
            file_exists = os.path.exists(self.shadow_log_file)
            with open(self.shadow_log_file, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Ticker", "Prediction", "Confidence", "Is_Confident", "Vote_Split"])
                
                timestamp = get_now_ist().strftime("%Y-%m-%d %H:%M:%S")
                ensemble = signal_data.get("Ensemble Voter", {})
                writer.writerow([
                    timestamp, 
                    ticker, 
                    ensemble.get("prediction", "N/A"), 
                    f"{ensemble.get('confidence', 0):.4f}", 
                ])
        except Exception as e:
            logger.error(f"Failed to log shadow trade: {e}")

    async def _retry_wrapper(self, func, *args, retries=3, delay=1, **kwargs):
        """Helper to retry any operation with exponential backoff and silent re-auth."""
        for i in range(retries):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return await asyncio.to_thread(func, *args, **kwargs)
            except Exception as e:
                err_msg = str(e).upper()
                # If error looks like a session expiry, force re-login
                if any(x in err_msg for x in ["TOKEN", "SESSION", "EXPIRED", "INVALID", "AG8001"]):
                    logger.warning("Session might have expired. Triggering silent re-auth...")
                    from src.utils import get_smartapi_client
                    self.client = get_smartapi_client(force_new=True)
                
                if i == retries - 1: raise
                wait = delay * (2 ** i)
                logger.warning(f"Operation failed ({e}). Retrying in {wait}s... (Attempt {i+2}/{retries})")
                await asyncio.sleep(wait)

    async def check_system_health(self) -> bool:
        """Silently repairs critical system components (DB, API)."""
        try:
            # 1. Check Database
            if not self.db.pool:
                await self.db.connect()
            
            # 2. Check SmartAPI Session
            # get_smartapi_client() now handles its own self-healing re-auth
            self.client = get_smartapi_client()
            if not self.client:
                await telegram_bot.send_error_alert("CRITICAL: API REPAIR FAILED", "Bot could not re-authenticate automatically. Credentials might be invalid.", suggested_action="Check .env on AWS")
                return False
                
            return True
        except Exception as e:
            logger.error(f"Self-heal monitor failed: {e}")
            return False

    async def get_account_info(self):
        if self.paper_mode:
            current_portfolio_value = self.virtual_cash
            for t, pos in self.positions.items():
                ltp = await self.get_live_price(t)
                if ltp <= 0: ltp = pos.get("entry_price", 0)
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
        """Returns the current position for a ticker, checking internal state first."""
        # Mastery Step 2.2: Check unified internal positions first (Paper and tracked Live)
        pos = self.positions.get(ticker)
        if pos:
            # Note: We don't await here to keep sync, or we convert whole stack.
            # For status display, we'll usecached prices if possible.
            # But here let's try to keep it simple.
            ltp = 0.0 # Will be updated in status loop
            entry_price = pos["entry_price"]
            pnl_pct = (ltp - entry_price) / entry_price if entry_price > 0 else 0
            return {
                "qty": pos["qty"],
                "avg_entry_price": entry_price,
                "current_price": ltp,
                "unrealized_plpc": pnl_pct
            }
            
    async def get_live_price(self, ticker: str) -> float:
        """Retrieves current price for a ticker (Used for individual checks)."""
        try:
            atoken = self.angel_info.get(ticker, {}).get("token")
            if not atoken: return 0.0
            
            # Simple LTP call
            res = await self._retry_wrapper(self.client.ltpData, "NSE", f"{ticker}-EQ", atoken)
            if res and res.get('status') and res.get('data'):
                return float(res['data'].get('ltp', 0))
            return 0.0
        except Exception as e:
            logger.error(f"Error getting live price for {ticker}: {e}")
            return 0.0

    async def get_bulk_prices(self) -> dict:
        """Efficiently fetches all ticker prices in as few API calls as possible."""
        prices = {}
        # Angel One allows fetching multiple LTPs or using Websocket. 
        # For simplicity and reliability in this script, we'll batch LTP requests.
        for ticker in self.tickers:
            price = await self.get_live_price(ticker)
            if price > 0: prices[ticker] = price
        return prices

    async def get_live_price(self, ticker: str):
        """Fetches the latest price with rate limiting (3 req/sec)."""
        try:
            if not getattr(self, 'client', None): return 0.0
            
            # Throttle to avoid Angel One's 3 req/sec limit
            await asyncio.sleep(0.35) 
            
            info = self.angel_info.get(ticker)
            if not info: return 0.0
            
            # Use to_thread if SmartAPI client call is blocking
            res = await asyncio.to_thread(self.client.ltpData, "NSE", info["symbol"], info["token"])
            if res and res.get('status'):
                return float(res['data']['ltp'])
            return 0.0
        except Exception as e:
            logger.error(f"Failed to fetch LTP for {ticker}: {e}")
            return 0.0

    async def place_buy_order(self, ticker: str, current_price: float, confidence: float = 0.0):
        try:
            # 1. Duplicate Protection: Don't buy if we already have a position
            if ticker in self.positions:
                logger.info(f"Skipping buy for {ticker}: Position already open.")
                return None

            info = self.angel_info.get(ticker)
            if not info: return None

            if current_price <= 0:
                current_price = await self.get_live_price(ticker)
                
            # 2. Hardened Price Validation
            if current_price <= 0:
                console.print(f"[red]Cannot buy {ticker}: Could not determine current price (LTP was 0).[/red]")
                return None
                    
            account = await self.get_account_info()
            available_cash = account["buying_power"]
            
            # Dynamic Sizing Logic
            max_alloc = 0.5 # Max 50% of available cash per trade
            allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
            
            dollar_amount = available_cash * allocation_pct
            qty = int(dollar_amount // current_price)
            
            if qty < 1:
                console.print(f"[yellow]Insufficient buying power for {ticker} (Allocation: ₹{dollar_amount:,.2f})[/yellow]")
                return None
            
            # Mastery Step 2.2: Calculate ROBO (Bracket Order) parameters
            # Squareoff and Stoploss are absolute DISTANCES from entry price
            # Must be aligned to 0.05 tick size
            sq_pips = round((current_price * PROFIT_TARGET_PCT) / 0.05)
            sl_pips = round((current_price * STOP_LOSS_PCT) / 0.05)
            
            sq_off = round(max(1, sq_pips) * 0.05, 2)
            sl_val = round(max(1, sl_pips) * 0.05, 2)
            limit_price = round(round(current_price / 0.05) * 0.05, 2)

            if self.paper_mode:
                cost = qty * current_price
                
                # Mastery Step 2: Database Persistence
                sl_abs = current_price - sl_val
                tp_abs = current_price + sq_off
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "PAPER", sl_abs, tp_abs)
                
                self.positions[ticker] = {
                    "id": trade_id,
                    "qty": qty,
                    "entry_price": current_price,
                    "best_price": current_price,
                    "symbol": info["symbol"],
                    "token": info["token"],
                    "sl": sl_abs,
                    "tp": tp_abs,
                    "variety": "PAPER"
                }
                # Fetch meta for reasoning
                signal = await self.db.get_latest_signal(ticker)
                meta = signal.get("meta") if signal else {}
                
                await telegram_bot.send_trade_alert(ticker, "PAPER BUY", current_price, confidence, "AI SIGNAL", meta=meta)
                self.virtual_cash -= cost # Deduct only on absolute success
                self._save_paper_state() # Hardening: Save state immediately
                return trade_id

            # LIVE MODE: Try Bracket Order (ROBO) first
            orderparams = {
                "variety": "ROBO",
                "tradingsymbol": info["symbol"],
                "symboltoken": str(info["token"]),
                "transactiontype": "BUY",
                "exchange": "NSE",
                "ordertype": "LIMIT",
                "producttype": "BO",
                "duration": "DAY",
                "price": str(round(current_price / 0.05) * 0.05), # Nearest tick
                "squareoff": str(sq_off),
                "stoploss": str(sl_val),
                "quantity": str(qty)
            }
            
            try:
                # The response from SmartAPI for placeOrder is usually the order ID (string) if successful
                res = await self._retry_wrapper(self.client.placeOrder, orderparams)
                
                # Check if response is a dict (error) or a string (order_id)
                if isinstance(res, dict) and not res.get('status'):
                    raise Exception(res.get('message', 'Unknown API Error'))
                
                order_id = res
                console.print(f"[bold green]✔ LIVE BRACKET ORDER: {qty} {ticker} @ ₹{limit_price:,.2f} [ID: {order_id}][/bold green]")
                console.print(f"[dim]   (TP: +₹{sq_off:.2f} | SL: -₹{sl_val:.2f})[/dim]")
                
                # Record in DB and internal state for double-safety tracking
                sl_abs = round(current_price - sl_val, 2)
                tp_abs = round(current_price + sq_off, 2)
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "LIVE", sl_abs, tp_abs)
                self.positions[ticker] = {
                    "id": trade_id,
                    "qty": qty,
                    "entry_price": current_price,
                    "sl": sl_abs,
                    "tp": tp_abs,
                    "order_id": order_id,
                    "variety": "ROBO"
                }
                # Fetch meta for reasoning
                signal = await self.db.get_latest_signal(ticker)
                meta = signal.get("meta") if signal else {}
                
                await telegram_bot.send_trade_alert(ticker, "LIVE BUY (BO)", current_price, confidence, "EXCHANGE MANAGED", meta=meta)
                self._save_paper_state() # Hardening: Save state immediately
                return order_id
            except Exception as e:
                logger.warning(f"Bracket Order failed for {ticker}: {e}. Falling back to NORMAL order.")
                
                # Fallback to NORMAL / DELIVERY - Reconstruct completely to avoid ROBO pollution
                fallback_params = {
                    "variety": "NORMAL",
                    "tradingsymbol": info["symbol"],
                    "symboltoken": str(info["token"]),
                    "transactiontype": "BUY",
                    "exchange": "NSE",
                    "ordertype": "MARKET",
                    "producttype": "DELIVERY",
                    "duration": "DAY",
                    "price": "0",
                    "quantity": str(qty)
                }
                
                res = await self._retry_wrapper(self.client.placeOrder, fallback_params)
                if isinstance(res, dict) and not res.get('status'):
                    raise Exception(res.get('message', 'Fallback Order Failed'))
                
                order_id = res
                console.print(f"[bold yellow]✔ LIVE NORMAL ORDER (Fallback): {qty} {ticker} @ ~₹{current_price:,.2f} [ID: {order_id}][/bold yellow]")
                
                sl_abs = round(current_price - sl_val, 2)
                tp_abs = round(current_price + sq_off, 2)
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "LIVE", sl_abs, tp_abs)
                self.positions[ticker] = {
                    "id": trade_id,
                    "qty": qty,
                    "entry_price": current_price,
                    "sl": sl_abs,
                    "tp": tp_abs,
                    "order_id": order_id,
                    "variety": "NORMAL"
                }
                # Fetch meta for reasoning
                signal = await self.db.get_latest_signal(ticker)
                meta = signal.get("meta") if signal else {}
                
                await telegram_bot.send_trade_alert(ticker, "LIVE BUY (NORMAL)", current_price, confidence, "BOT MANAGED SL/TP", meta=meta)
                self._save_paper_state() # Hardening: Save state immediately
                return order_id
            
        except Exception as e:
            console.print(f"[red]Failed to place buy order for {ticker}: {e}[/red]")
            await telegram_bot.send_error_alert("ORDER PLACEMENT FAILED", f"Failed to buy {ticker}: {str(e)}", suggested_action="Check Angel One Dashboard / Funds")
            return None
        
    async def place_sell_order(self, ticker: str, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            info = self.angel_info.get(ticker)
            if not info: return False

            pos = self.positions.get(ticker)
            if not pos: return False
                
            qty = pos["qty"]
            entry_price = pos["entry_price"]
            variety = pos.get("variety", "NORMAL")

            if self.paper_mode:
                current_price = await self.get_live_price(ticker)
                realized_pnl = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                
                await self.db.close_trade(pos["id"], current_price, realized_pnl)
                del self.positions[ticker]
                console.print(f"[bold magenta]✔ PAPER SELL ({reason}): {qty} {ticker} @ ~₹{current_price:,.2f} [PnL: {realized_pnl*100:.2f}%][/bold magenta]")
                await telegram_bot.send_trade_alert(ticker, f"PAPER SELL ({reason})", current_price, realized_pnl)
                self.virtual_cash += (qty * current_price) # Critical Fix: Actually refund the cash
                self._save_paper_state() # Hardening: Save state immediately
                return True

            # LIVE SELL 
            if variety == "ROBO":
                # For ROBO, manual exit requires cancelling legs. 
                # For this version, we log it and recommend manual intervention in Angel app if needed.
                console.print(f"[yellow]⚠ ROBO EXIT ({reason}) for {ticker}: Please manage exit in Angel app (Exchange-Side SL/TP active).[/yellow]")
                await telegram_bot.send_trade_alert(ticker, f"ROBO ALERT ({reason})", 0.0, 0.0, "EXCHANGE MANAGED - Check App")
                # We don't delete from self.positions yet; _update_managed_positions will detect when it's closed.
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
                "quantity": str(qty)
            }
            res = await self._retry_wrapper(self.client.placeOrder, orderparams)
            if isinstance(res, dict) and not res.get('status'):
                raise Exception(res.get('message', 'Sell Order Failed'))
            
            order_id = res
            console.print(f"[bold red]✔ LIVE SELL ({reason}): {qty} {ticker} [ID: {order_id}][/bold red]")
            
            # Close in DB
            ltp = await self.get_live_price(ticker)
            pnl = (ltp - entry_price) / entry_price if entry_price > 0 else 0.0
            await self.db.close_trade(pos["id"], ltp, pnl)
            
            await telegram_bot.send_trade_alert(ticker, f"LIVE SELL ({reason})", ltp, pnl)
            del self.positions[ticker]
            self._save_paper_state() # Hardening: Save state immediately
            return True
        except Exception as e:
            console.print(f"[red]Failed to place sell order for {ticker}: {e}[/red]")
            await telegram_bot.send_error_alert("ORDER PLACEMENT FAILED", f"Failed to sell {ticker}: {str(e)}", suggested_action="Check holdings and API connectivity")
            return False
        
    async def get_signal(self, ticker: str) -> dict:
        async with self.semaphore:
            try:
                # yfinance/SmartAPI constraints: 15m data only available for last 60d
                period = "60d"
                if self.interval in ["1m", "5m"]: period = "7d"
                elif self.interval in ["15m", "30m"]: period = "45d"
                
                # Use to_thread for blocking fetch_stock_data call
                df_raw = await asyncio.to_thread(fetch_stock_data, ticker, period=period, interval=self.interval)
                if df_raw.empty:
                    return {}
                
                sentiment = await asyncio.to_thread(fetch_news_sentiment, ticker)
                df_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe="hourly", training=False)
                
                if df_features.empty:
                    return {}
                
                if not self._models_loaded:
                    async with self.model_lock:
                        # Double-check inside lock
                        if not self._models_loaded:
                            console.print(f"[yellow]Training models for {ticker} (First run)...[/yellow]")
                            df_train_raw = await asyncio.to_thread(fetch_stock_data, ticker, period="365d", interval=self.interval)
                            df_train_features = await asyncio.to_thread(add_features, df_train_raw, current_sentiment=sentiment, timeframe="hourly", training=True)
                            
                            if not df_train_features.empty and len(df_train_features) > 100:
                                await asyncio.to_thread(self.predictor.train_models, df_train_features)
                                await asyncio.to_thread(self.predictor.save_models, self.models_dir)
                                self._models_loaded = True
                                console.print(f"[green]✔ Models trained successfully for {ticker}![/green]")
                            else:
                                logger.warning(f"Insufficient training data for {ticker} even with 365d lookback.")
                    
                last_row = df_features.tail(1).copy()
                res = await asyncio.to_thread(self.predictor.infer_live, last_row)
                
                # 2. Hardened Signal Validation (Panic Alert)
                if res:
                    res["last_price"] = float(last_row['Close'].iloc[-1])
                    
                    # Add technical indicators for Telegram context
                    for col in ['RSI_14', 'MACD', 'Sentiment_Proxy']:
                        if col in last_row.columns:
                            res[col] = float(last_row[col].iloc[-1])
                    
                    # 2. Resilient Signal Extraction (Hardness: Safe access helper)
                    avg_pred, conf, votes = self._get_ensemble_signal(res)
                    
                    # Panic Alert: If confidence is literally 0.0 during market hours, something is broken.
                    if conf <= 0.0 and is_market_open():
                        logger.error(f"CRITICAL: Zero confidence signal for {ticker}. Model/Data pipeline might be corrupted.")
                        await telegram_bot.send_error_alert(
                            "ZERO CONFIDENCE SIGNAL", 
                            f"Model failed to produce a valid probability for {ticker}.",
                            suggested_action="Check AWS logs / Retrain models"
                        )
                    
                    await self.db.log_signal(ticker, avg_pred, conf, voter_split=votes, meta=res)
                    
                return res
                
            except Exception as e:
                logger.error(f"Signal generation error for {ticker}: {e}")
                return {}

    def _get_ensemble_signal(self, res: dict) -> tuple:
        """Safely extracts prediction, confidence, and vote split from the ensemble output."""
        try:
            ensemble = res.get("Ensemble Voter", {})
            pred = ensemble.get("prediction", 0)
            conf = ensemble.get("confidence", 0.0)
            votes = ensemble.get("vote_split", "N/A")
            return pred, conf, votes
        except Exception as e:
            logger.warning(f"Resilient Extraction failed: {e}")
            return 0, 0.0, "ERROR"
    
    def _print_status(self, all_signals: dict, account: dict):
        mode_prefix = "[PORTFOLIO] " if self.paper_mode else ""
        table = Table(title=f"[bold]{mode_prefix}Live Portfolio Status[/bold] | {get_now_ist().strftime('%H:%M:%S')}")
        table.add_column("Ticker", style="cyan")
        table.add_column("Position", style="white")
        table.add_column("Price", style="white")
        table.add_column("Signal", style="white")
        table.add_column("Conf", style="white")
        table.add_column("PnL%", style="white")
        
        for ticker in self.tickers:
            pos = self.positions.get(ticker) # Simplified get_current_position check
            ltp = all_signals.get(ticker, {}).get("last_price", 0.0) 
            signal = all_signals.get(ticker, {})
            ensemble = signal.get("Ensemble Voter", {})
            vote = ensemble.get("prediction", "N/A")
            conf = ensemble.get("confidence", 0)
            
            # Position Cell
            pos_str = "[dim]-[/dim]"
            pnl_str = "[dim]-[/dim]"
            if pos:
                pos_str = f"[bold green]{pos['qty']}[/bold green]"
                entry_price = pos["entry_price"]
                pnl = ((ltp - entry_price) / entry_price if entry_price > 0 else 0) * 100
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
                ltp = all_signals.get(ticker, {}).get("last_price", 0.0)
                entry = pos["entry_price"]
                pos_type = pos.get("type", "LONG")
                pnl = ((ltp - entry) / entry if entry > 0 and pos_type == "LONG" else (entry - ltp) / entry if entry > 0 else 0.0) * 100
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
    
    async def _trigger_daily_report(self, account_info: dict):
        """Calculates and sends the daily performance report."""
        try:
            p_type = "PAPER" if self.paper_mode else "LIVE"
            stats = await self.db.get_daily_stats(p_type)
            
            # FINAL NET WORTH (Current Liquidation Value)
            final_net_worth = account_info.get('portfolio_value', 100000.0)
            
            # OPENING BALANCE (Start of Day or Absolute Latest Fallback)
            opening_bal = await self.db.get_opening_balance(p_type)
            if opening_bal is None or opening_bal == 0:
                opening_bal = final_net_worth # If first ever run, today's return is 0
                
            # DAILY RETURN (Total Growth today)
            daily_return_val = final_net_worth - opening_bal
            daily_return_perc = (daily_return_val / opening_bal * 100) if opening_bal > 0 else 0.0
            
            # Prepare stats for Telegram
            stats['net_worth'] = final_net_worth
            realized_pnl = stats.get('total_pnl_val', 0.0)
            unrealized_pnl = daily_return_val - realized_pnl
            
            stats['total_pnl_val'] = realized_pnl
            stats['unrealized_pnl'] = unrealized_pnl
            stats['total_pnl_perc'] = daily_return_perc
            
            # 2. Calculate Shadow Equity and Stats
            shadow_stats = await self.db.get_daily_stats("SHADOW")
            shadow_equity = await self._calculate_shadow_equity()
            
            shadow_opening = await self.db.get_opening_balance("SHADOW")
            if shadow_opening is None or shadow_opening == 0:
                shadow_opening = shadow_equity
                
            s_daily_return = shadow_equity - shadow_opening
            s_realized = shadow_stats.get('total_pnl_val', 0.0)
            s_unrealized = s_daily_return - s_realized
            
            shadow_stats['net_worth'] = shadow_equity
            shadow_stats['total_pnl_val'] = s_realized
            shadow_stats['unrealized_pnl'] = s_unrealized
            shadow_stats['total_pnl_perc'] = (s_daily_return / shadow_opening * 100) if shadow_opening > 0 else 0.0
            
            await telegram_bot.send_daily_report(stats, shadow_stats)
            console.print("[bold green]🏁 Daily performance report sent to Telegram.[/bold green]")
        except Exception as e:
            logger.error(f"Failed to send daily report: {e}")

    async def _evaluate_ticker(self, ticker: str) -> dict:
        """Evaluates a single ticker, generates fresh AI signals."""
        # Add slight jitter to stagger parallel requests
        await asyncio.sleep(random.uniform(0, 2))
        
        # Generate fresh signal
        signal = await self.get_signal(ticker)
        if signal:
            # Log/Execute Shadow Trade for ALL signals to track accuracy in both directions
            ensemble = signal.get("Ensemble Voter", {})
            pred = ensemble.get("prediction")
            price = await self.get_live_price(ticker)
            if price <= 0:
                logger.warning(f"Skipping {ticker} evaluation: Live price could not be resolved.")
                return None
                
            conf = ensemble.get("confidence", 0.0)
            
            if pred == 1:
                await self._execute_shadow_buy(ticker, price, conf)
            elif pred == 0:
                await self._execute_shadow_short(ticker, price, conf)
                
            # Rate limit protection: pause between stock scans
            await asyncio.sleep(1.5)
            return signal
        return {}

    async def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Portfolio Scanner for {', '.join(self.tickers)}...[/bold blue]")
        if self.paper_mode:
            console.print("[bold magenta]⚠ OPERATING IN SHARED PORTFOLIO PAPER MODE ⚠[/bold magenta]")
        
        while self.running:
            try:
                # 0. CONNECT TO DB (Only once)
                if not self.db.pool:
                    await self.db.connect()
                    await self._load_states_from_db()
                
                # 0. SYSTEM HEALTH CHECK (Safety First)
                health_ok = await self.check_system_health()
                if not health_ok:
                    logger.error("System health check FAILED. Retrying in 60s...")
                    await self._interruptible_sleep(60)
                    continue

                # 0.1 WARM UP SESSION (Avoid parallel login race conditions)
                await asyncio.to_thread(get_smartapi_client)
                
                account = await self.get_account_info()
                all_signals = {}
                
                # 0.2 Bulk Price Fetching (Efficiency Optimization)
                current_prices = await self.get_bulk_prices()
                
                # 0.3 Morning Heartbeat (Proactive Health)
                now = get_now_ist()
                if is_market_open() and now.hour == 9 and now.minute >= 16 and self.last_heartbeat_date != now.date():
                    p_type = "PAPER" if self.paper_mode else "LIVE"
                    p_opening = await self.db.get_opening_balance(p_type) or account["portfolio_value"]
                    s_opening = await self.db.get_opening_balance("SHADOW") or await self._calculate_shadow_equity()
                    
                    msg = (
                        f"✅ <b>SYSTEM ONLINE: MARKET OPEN</b>\n"
                        f"--------------------\n"
                        f"Bot is active and scanning {len(self.tickers)} stocks.\n"
                        f"• <b>{p_type} Start:</b> ₹{p_opening:,.2f}\n"
                        f"• <b>SHADOW Start:</b> ₹{s_opening:,.2f}\n"
                        f"--------------------\n"
                        f"<i>Good luck for today's session!</i>"
                    )
                    await telegram_bot.send_message(msg)
                    self.last_heartbeat_date = now.date()
                    logger.info("Morning heartbeat sent to Telegram.")

                # 1. EVALUATE ALL TICKERS IN PARALLEL
                eval_tasks = [self._evaluate_ticker(ticker) for ticker in self.tickers]
                results = await asyncio.gather(*eval_tasks)

                # Zip results back to tickers
                for ticker, signal in zip(self.tickers, results):
                    if signal:
                        all_signals[ticker] = signal
                        # Inject bulk price to signal metadata for consistent dashboarding
                        if ticker in current_prices:
                            all_signals[ticker]["last_price"] = current_prices[ticker]

                # 1.1 Update ALL Positions (Managed + Shadow)
                await self._update_managed_positions(prices=current_prices)
                await self._update_shadow_positions(prices=current_prices)
                
                # 2. PRINT DASHBOARD
                self._print_status(all_signals, account)
                
                # 3. EXECUTE NEW TRADES
                if is_market_open() or run_once:
                    # Sort candidates by confidence (descending)
                    candidates = []
                    for t, sig in all_signals.items():
                        ensemble = sig.get("Ensemble Voter", {})
                        if ensemble.get("is_confident"):
                            pred = ensemble.get("prediction")
                            conf = ensemble.get("confidence", 0.0)
                            candidates.append({
                                "ticker": t,
                                "prediction": pred,
                                "confidence": conf
                            })
                    
                    candidates.sort(key=lambda x: x["confidence"], reverse=True)
                    
                    # Collect signals for summary
                    signals_to_report = []
                    for entry in candidates:
                        ticker = entry["ticker"]
                        conf = entry["confidence"]
                        pred = entry["prediction"]
                        action_str = "BUY" if pred == 1 else "SELL"
                        
                        signals_to_report.append({"ticker": ticker, "action": action_str, "conf": f"{conf*100:.1f}%"})
                        
                        # Signal Deduplication: Only execute BUY orders if NOT already in position
                        if pred == 1 and not self.positions.get(ticker):
                            # Pass the scan price directly to avoid a redundant API call and slippage
                            ltp_from_scan = all_signals.get(ticker, {}).get("last_price", 0.0)
                            console.print(f"[bold green]🚀 BUY Signal Detected for {ticker} (Conf: {conf*100:.1f}%) — Evaluating trade...[/bold green]")
                            await self.place_buy_order(ticker, current_price=ltp_from_scan, confidence=conf)
                            # Update account info after each buy to reflect reduced cash
                            account = await self.get_account_info()
                        elif pred == 1 and self.positions.get(ticker):
                            console.print(f"[dim]ℹ Skipping BUY for {ticker}: Already in position.[/dim]")
                            
                    # 3.1 Silence 2-minute scan summaries (Hourly only)
                    # await telegram_bot.send_scan_summary(signals_to_report)
                
                # Mastery Step 2: Log Portfolio Snapshots (Log true liquidation value for returns)
                p_val = account["portfolio_value"]
                c_val = account["cash"]
                shadow_equity = await self._calculate_shadow_equity()
                
                await self.db.log_portfolio_state(p_val, c_val, 0.0, "PAPER" if self.paper_mode else "LIVE")
                await self.db.log_portfolio_state(shadow_equity, self.shadow_cash, 0.0, "SHADOW")

                # Mastery Step 2.1: Enforced Hourly Summary (instead of every 2 mins)
                now = get_now_ist()
                should_send_summary = False
                if self.last_hourly_summary_time is None:
                    should_send_summary = True
                else:
                    elapsed = (now - self.last_hourly_summary_time).total_seconds()
                    if elapsed >= 3600: # 60 minutes
                        should_send_summary = True
                
                if should_send_summary and is_market_open():
                    daily_trades = await self.db.get_all_daily_trades()
                    current_prices = {t: sig.get("last_price", 0) for t, sig in all_signals.items()}
                    
                    # Calculate true Shadow Equity instead of just Raw Cash
                    shadow_equity = self.shadow_cash
                    for st, spos in self.shadow_positions.items():
                        current = current_prices.get(st, spos.get('best_price', spos['entry_price']))
                        if current <= 0: current = spos.get('entry_price', 0)
                        if spos.get('type', 'LONG') == 'LONG':
                            shadow_equity += spos['qty'] * current
                        else:
                            shadow_equity -= spos['qty'] * current
                    
                    # Calculate accurate Hourly Return % relative to day start
                    p_type = "PAPER" if self.paper_mode else "LIVE"
                    p_opening = await self.db.get_opening_balance(p_type)
                    if p_opening is None or p_opening == 0: p_opening = p_val
                    
                    s_opening = await self.db.get_opening_balance("SHADOW")
                    if s_opening is None or s_opening == 0: s_opening = shadow_equity
                    
                    p_return = (p_val - p_opening) / p_opening * 100 if p_opening > 0 else 0.0
                    s_return = (shadow_equity - s_opening) / s_opening * 100 if s_opening > 0 else 0.0
                            
                    await telegram_bot.send_hourly_summary(
                        paper_equity=p_val,
                        shadow_equity=shadow_equity,
                        daily_trades=daily_trades,
                        current_prices=current_prices,
                        paper_return_perc=p_return,
                        shadow_return_perc=s_return
                    )
                    self.last_hourly_summary_time = now
                    logger.info(f"🕐 Hourly Summary sent to Telegram. Paper Equity: ₹{p_val:,.2f} | Shadow Equity: ₹{shadow_equity:,.2f}")
                else:
                    logger.info(f"💓 Internal Heartbeat: Scan complete. Next summary in {60 - int((now - self.last_hourly_summary_time).total_seconds() // 60) if self.last_hourly_summary_time else 0}m")

                if run_once:
                    if self.paper_mode:
                        self._save_paper_state()
                    console.print("\n[bold green]✅ PORTFOLIO SCAN COMPLETE. Exiting.[/bold green]")
                    break
                    
                # 4. SLEEP
                if is_market_open():
                    self.market_was_open = True
                    console.print(f"\n[dim]Market Open. Sleeping {self.check_interval // 60}m...[/dim]\n")
                    await self._interruptible_sleep(self.check_interval)
                else:
                    if self.market_was_open:
                        await self._trigger_daily_report(account)
                        self.market_was_open = False
                        
                    secs = seconds_until_next_open()
                    console.print(f"\n[bold yellow]🌙 Market closed. Bot sleeping until next NSE open.[/bold yellow]")
                    await self._interruptible_sleep(secs)
                
            except KeyboardInterrupt:
                console.print("\n[bold red]Bot stopped by user.[/bold red]")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                if run_once: break
                time.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Stock AI Trading Bot")
    parser.add_argument("--tickers", type=str, default=None, 
                        help="Comma-separated stock tickers (e.g. RELIANCE,HDFCBANK,TCS)")
    parser.add_argument("--paper", action="store_true", help="Run in paper trading mode")
    parser.add_argument("--cron", action="store_true", help="Run once and exit")
    parser.add_argument("--threshold", type=float, help="Override confidence threshold (0.5 to 1.0)")
    parser.add_argument("--frequency", type=int, help="Check frequency in minutes (default: 60)")
    parser.add_argument("--interval", type=str, help="Data interval (1m, 5m, 15m, 1h, 1d)")
    parser.add_argument("--watchlist", type=str, default="config/watchlist.json", 
                        help="Path to watchlist JSON (default: config/watchlist.json)")
    args = parser.parse_args()
    
    ticker_list = []
    if args.tickers:
        # User explicitly provided tickers via --tickers
        ticker_list = [t.strip() for t in args.tickers.split(",")]
        console.print(f"[green]🎯 Running specific tickers: {', '.join(ticker_list)}[/green]")
    elif os.path.exists(args.watchlist):
        try:
            with open(args.watchlist, "r") as f:
                data = json.load(f)
                ticker_list = data.get("tickers", [])
                console.print(f"[green]📂 Loaded {len(ticker_list)} stocks from {args.watchlist}[/green]")
        except Exception as e:
            console.print(f"[red]Error loading watchlist: {e}[/red]")
            ticker_list = ["RELIANCE"]
    else:
        # Absolute fallback
        ticker_list = ["RELIANCE"]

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
    
    try:
        asyncio.run(trader.run(run_once=args.cron))
    except Exception as e:
        console.print(f"[bold red]FATAL CRASH: {e}[/bold red]")
        from src.notifications import telegram_bot
        # Since we are already in the exit path, we can try one last async send.
        loop = asyncio.new_event_loop()
        loop.run_until_complete(telegram_bot.send_error_alert(
            "FATAL BOT CRASH", 
            f"The bot has encountered an unhandled exception and stopped: {str(e)}", 
            suggested_action="Check AWS logs for immediate restart."
        ))
