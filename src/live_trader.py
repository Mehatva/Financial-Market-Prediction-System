"""
src/live_trader.py
==================
Phase 2: Live AI Trading Bot for Indian Markets (Angel One)
Advanced Version with Telegram Notifications and Multi-Ticker Support.

Usage:
    python src/live_trader.py --tickers RELIANCE,INFY --paper
"""
import os
import sys
import asyncio
import time
import json
import random
import csv
import logging
import argparse
import numpy as np
import signal
import logging.handlers
from datetime import datetime, timedelta
import pytz

# Resolve Mac-specific segmentation faults for scientific libraries
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Add workspace root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.data_fetcher import fetch_stock_data, fetch_news_sentiment
from src.feature_engineering import add_features
from src.models import MarketPredictor
from src.database.db_manager import DBManager
from src.notifications import telegram_bot
from src.utils import (
    get_smartapi_client, get_token_info, get_now_ist, 
    is_market_open, seconds_until_next_open
)

load_dotenv()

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

DEFAULT_CHECK_INTERVAL_SECONDS = 120  # 2 minutes
POSITION_PCT = 0.95
PROFIT_TARGET_PCT = 0.015
STOP_LOSS_PCT = 0.015
TRAILING_STOP_ACTIVATION_PCT = 0.010
TRAILING_STOP_CALLBACK_PCT = 0.005

ET_TZ = pytz.timezone("Asia/Kolkata")

class LiveTrader:
    def __init__(self, tickers: list, paper_mode: bool = False):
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
        
        if os.path.exists(self.models_dir) and self._models_loaded: 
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
        self.last_heartbeat_date = None
        
        self.db = DBManager()
        self.state_file = "paper_portfolio_state.json"
        self.log_file = "paper_portfolio_trades.csv"
        self.shadow_state_file = "shadow_portfolio_state.json"
        self.shadow_log_file = "logs/shadow_results.csv"
        os.makedirs("logs", exist_ok=True)
        
        self._load_shadow_state()
        if self.paper_mode:
            self._load_paper_state()
            
        self.semaphore = asyncio.Semaphore(1)
        self.model_lock = asyncio.Lock()
        self.shutdown_event = asyncio.Event()
        self._setup_signal_handlers()
        
        # Pre-load Models
        try:
            if os.path.exists(os.path.join(self.models_dir, "scaler.pkl")):
                self.predictor.load_models(self.models_dir)
                self._models_loaded = True
                console.print(f"[green]✔ Persistent Models Loaded from {self.models_dir}[/green]")
        except Exception as e:
            logger.warning(f"Failed to pre-load models: {e}")

    def _setup_signal_handlers(self):
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(self._shutdown(s)))
        except (NotImplementedError, RuntimeError):
            pass

    async def _shutdown(self, sig):
        logger.info(f"🛑 Received signal {sig.name}. Shutting down gracefully...")
        self.running = False
        self.shutdown_event.set()
        self._save_paper_state()
        self._save_shadow_state()
        logger.info("✔ Final states flushed to disk.")

    async def _interruptible_sleep(self, seconds):
        try:
            await asyncio.wait_for(self.shutdown_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _check_retrain_needed(self):
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            mtime = os.path.getmtime(scaler_path)
            last_train = datetime.fromtimestamp(mtime, tz=ET_TZ)
            age_days = (get_now_ist() - last_train).days
            if age_days >= 7:
                logger.info(f"Models are {age_days} days old. Forcing weekly retrain...")
                self._models_loaded = False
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
        try:
            paper_bal = await self.db.get_latest_balance("PAPER")
            if paper_bal is not None:
                self.virtual_cash = paper_bal
            else:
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
                    "best_price": t['entry_price']
                }
            
            console.print(f"[green]✔ Recovery Complete: Loaded {len(self.positions)} Paper and {len(self.shadow_positions)} Shadow positions from DB.[/green]")
        except Exception as e:
            logger.error(f"Failed to load state from DB: {e}")

    async def _calculate_shadow_equity(self):
        equity = self.shadow_cash
        for t, pos in self.shadow_positions.items():
            price = pos.get('ltp', pos['entry_price'])
            if pos.get('type', 'LONG') == 'LONG':
                equity += pos['qty'] * price
            else:
                equity -= pos['qty'] * price
        return equity

    async def _execute_shadow_buy(self, ticker: str, price: float, confidence: float):
        if ticker in self.shadow_positions: return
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
        self._save_shadow_state()

    async def _execute_shadow_short(self, ticker: str, price: float, confidence: float):
        if ticker in self.shadow_positions: return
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
            "entry_time": get_now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence
        }
        console.print(f"[bold red]👻 SHADOW SHORT [SHORT] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold red]")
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
        self._save_shadow_state()

    async def _update_shadow_positions(self, prices: dict = None):
        for ticker in list(self.shadow_positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.shadow_positions[ticker]
            pos['ltp'] = current_price
            entry_price = pos["entry_price"]
            if "best_price" not in pos: pos["best_price"] = entry_price
            best_price = pos["best_price"]
            pos_type = pos.get("type", "LONG")
            
            if pos_type == "LONG":
                if current_price > best_price: pos["best_price"] = current_price
            else:
                if current_price < best_price: pos["best_price"] = current_price
            
            best_price = pos["best_price"]
            pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
            best_pnl_pct = (best_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - best_price) / entry_price if entry_price > 0 else 0.0
            
            if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                callback_pct = abs(best_price - current_price) / best_price if best_price > 0 else 0.0
                if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                    await self._execute_shadow_sell(ticker, current_price, reason="TRAILING STOP")
                    continue

            if pnl_pct >= PROFIT_TARGET_PCT:
                await self._execute_shadow_sell(ticker, current_price, reason="PROFIT TARGET")
            elif pnl_pct <= -STOP_LOSS_PCT:
                await self._execute_shadow_sell(ticker, current_price, reason="STOP LOSS")

    async def _update_managed_positions(self, prices: dict = None):
        for ticker in list(self.positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.positions[ticker]
            pos['ltp'] = current_price
            variety = pos.get("variety", "PAPER")
            entry_price = pos["entry_price"]
            sl = pos.get("sl", entry_price * (1 - STOP_LOSS_PCT))
            tp = pos.get("tp", entry_price * (1 + PROFIT_TARGET_PCT))
            
            if variety == "ROBO":
                if current_price <= sl or current_price >= tp:
                    reason = "STOP LOSS (Exchange)" if current_price <= sl else "PROFIT TARGET (Exchange)"
                    pnl_pct = (current_price - entry_price) / entry_price
                    await self.db.close_trade(pos["id"], current_price, pnl_pct)
                    console.print(f"[bold green]✔ ROBO CLOSED ({reason}): {ticker} @ ~₹{current_price:,.2f}[/bold green]")
                    await telegram_bot.send_trade_alert(ticker, f"BO EXIT ({reason})", current_price, pnl_pct)
                    del self.positions[ticker]
                    self._save_paper_state()
            else:
                if "best_price" not in pos: pos["best_price"] = entry_price
                if current_price > pos["best_price"]: pos["best_price"] = current_price
                best_price = pos["best_price"]
                pnl_pct = (current_price - entry_price) / entry_price
                best_pnl_pct = (best_price - entry_price) / entry_price
                
                if best_pnl_pct >= TRAILING_STOP_ACTIVATION_PCT:
                    callback_pct = (best_price - current_price) / best_price if best_price > 0 else 0.0
                    if callback_pct >= TRAILING_STOP_CALLBACK_PCT:
                        await self.place_sell_order(ticker, reason="TRAILING STOP")
                        continue

                if current_price <= sl:
                    await self.place_sell_order(ticker, reason="STOP LOSS")
                elif current_price >= tp:
                    await self.place_sell_order(ticker, reason="PROFIT TARGET")

    async def _retry_wrapper(self, func, *args, retries=3, delay=1, **kwargs):
        for i in range(retries):
            try:
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return await asyncio.to_thread(func, *args, **kwargs)
            except Exception as e:
                err_msg = str(e).upper()
                if any(x in err_msg for x in ["TOKEN", "SESSION", "EXPIRED", "INVALID", "AG8001"]):
                    logger.warning("Session might have expired. Triggering silent re-auth...")
                    get_smartapi_client(force_new=True)
                
                if i == retries - 1: raise
                wait = delay * (2 ** i)
                logger.warning(f"Operation failed ({e}). Retrying in {wait}s...")
                await asyncio.sleep(wait)

    async def check_system_health(self) -> bool:
        try:
            if not self.db.pool: await self.db.connect()
            self.client = get_smartapi_client()
            if not self.client:
                await telegram_bot.send_error_alert("CRITICAL: API REPAIR FAILED", "Bot could not re-authenticate automatically.", suggested_action="Check .env credentials")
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
            return {"cash": cash, "portfolio_value": cash, "buying_power": cash}
        except Exception as e:
            logger.error(f"Failed to fetch account info: {e}")
            return {"cash": 0, "buying_power": 0, "portfolio_value": 0}

    async def get_live_price(self, ticker: str) -> float:
        try:
            info = self.angel_info.get(ticker)
            if not info: return 0.0
            await asyncio.sleep(0.35) # Rate limit
            res = await asyncio.to_thread(self.client.ltpData, "NSE", info["symbol"], info["token"])
            if res and res.get('status'): return float(res['data']['ltp'])
            return 0.0
        except Exception as e:
            logger.error(f"Error getting live price for {ticker}: {e}")
            return 0.0

    async def get_bulk_prices(self) -> dict:
        prices = {}
        for ticker in self.tickers:
            price = await self.get_live_price(ticker)
            if price > 0: prices[ticker] = price
        return prices

    async def place_buy_order(self, ticker: str, current_price: float, confidence: float = 0.0):
        try:
            if ticker in self.positions: return None
            info = self.angel_info.get(ticker)
            if not info: return None
            if current_price <= 0: current_price = await self.get_live_price(ticker)
            if current_price <= 0: return None
                    
            account = await self.get_account_info()
            available_cash = account["buying_power"]
            max_alloc = 0.5 
            allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
            dollar_amount = available_cash * allocation_pct
            qty = int(dollar_amount // current_price)
            if qty < 1: return None
            
            sq_off = round(max(0.05, round((current_price * PROFIT_TARGET_PCT) / 0.05) * 0.05), 2)
            sl_val = round(max(0.05, round((current_price * STOP_LOSS_PCT) / 0.05) * 0.05), 2)

            if self.paper_mode:
                cost = qty * current_price
                sl_abs = current_price - sl_val
                tp_abs = current_price + sq_off
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "PAPER", sl_abs, tp_abs)
                self.positions[ticker] = {
                    "id": trade_id, "qty": qty, "entry_price": current_price, "best_price": current_price,
                    "symbol": info["symbol"], "token": info["token"], "sl": sl_abs, "tp": tp_abs, "variety": "PAPER"
                }
                signal = await self.db.get_latest_signal(ticker)
                await telegram_bot.send_trade_alert(ticker, "PAPER BUY", current_price, confidence, "AI SIGNAL", meta=signal.get("meta") if signal else {})
                self.virtual_cash -= cost
                self._save_paper_state()
                return trade_id

            # LIVE MODE
            orderparams = {
                "variety": "ROBO", "tradingsymbol": info["symbol"], "symboltoken": str(info["token"]),
                "transactiontype": "BUY", "exchange": "NSE", "ordertype": "LIMIT", "producttype": "BO",
                "duration": "DAY", "price": str(round(current_price / 0.05) * 0.05),
                "squareoff": str(sq_off), "stoploss": str(sl_val), "quantity": str(qty)
            }
            try:
                order_id = await self._retry_wrapper(self.client.placeOrder, orderparams)
                if isinstance(order_id, dict) and not order_id.get('status'): raise Exception(order_id.get('message'))
                
                sl_abs = round(current_price - sl_val, 2)
                tp_abs = round(current_price + sq_off, 2)
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "LIVE", sl_abs, tp_abs)
                self.positions[ticker] = {
                    "id": trade_id, "qty": qty, "entry_price": current_price, "sl": sl_abs, "tp": tp_abs, 
                    "order_id": order_id, "variety": "ROBO"
                }
                signal = await self.db.get_latest_signal(ticker)
                await telegram_bot.send_trade_alert(ticker, "LIVE BUY (BO)", current_price, confidence, "EXCHANGE MANAGED", meta=signal.get("meta") if signal else {})
                self._save_paper_state()
                return order_id
            except Exception as e:
                logger.warning(f"Bracket Order failed for {ticker}: {e}. Falling back to NORMAL.")
                fallback_params = {
                    "variety": "NORMAL", "tradingsymbol": info["symbol"], "symboltoken": str(info["token"]),
                    "transactiontype": "BUY", "exchange": "NSE", "ordertype": "MARKET", "producttype": "DELIVERY",
                    "duration": "DAY", "price": "0", "quantity": str(qty)
                }
                order_id = await self._retry_wrapper(self.client.placeOrder, fallback_params)
                trade_id = await self.db.save_trade(ticker, "LONG", current_price, qty, "LIVE", current_price - sl_val, current_price + sq_off)
                self.positions[ticker] = {
                    "id": trade_id, "qty": qty, "entry_price": current_price, "sl": current_price - sl_val, 
                    "tp": current_price + sq_off, "order_id": order_id, "variety": "NORMAL"
                }
                signal = await self.db.get_latest_signal(ticker)
                await telegram_bot.send_trade_alert(ticker, "LIVE BUY (NORMAL)", current_price, confidence, "BOT MANAGED", meta=signal.get("meta") if signal else {})
                self._save_paper_state()
                return order_id
        except Exception as e:
            logger.error(f"Buy order failed: {e}")
            await telegram_bot.send_error_alert("ORDER FAILED", f"Failed to buy {ticker}: {e}")
            return None

    async def place_sell_order(self, ticker: str, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            pos = self.positions.get(ticker)
            if not pos: return False
            info = self.angel_info.get(ticker)
            if not info: return False
                
            qty = pos["qty"]
            entry_price = pos["entry_price"]
            variety = pos.get("variety", "NORMAL")

            if self.paper_mode:
                current_price = await self.get_live_price(ticker)
                pnl = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                await self.db.close_trade(pos["id"], current_price, pnl)
                del self.positions[ticker]
                await telegram_bot.send_trade_alert(ticker, f"PAPER SELL ({reason})", current_price, pnl)
                self.virtual_cash += (qty * current_price)
                self._save_paper_state()
                return True

            if variety == "ROBO":
                await telegram_bot.send_trade_alert(ticker, f"ROBO ALERT ({reason})", 0.0, 0.0, "EXCHANGE MANAGED")
                return True

            orderparams = {
                "variety": "NORMAL", "tradingsymbol": info["symbol"], "symboltoken": str(info["token"]),
                "transactiontype": "SELL", "exchange": "NSE", "ordertype": "MARKET", "producttype": "DELIVERY",
                "duration": "DAY", "price": "0", "quantity": str(qty)
            }
            order_id = await self._retry_wrapper(self.client.placeOrder, orderparams)
            ltp = await self.get_live_price(ticker)
            pnl = (ltp - entry_price) / entry_price
            await self.db.close_trade(pos["id"], ltp, pnl)
            await telegram_bot.send_trade_alert(ticker, f"LIVE SELL ({reason})", ltp, pnl)
            del self.positions[ticker]
            self._save_paper_state()
            return True
        except Exception as e:
            logger.error(f"Sell order failed: {e}")
            await telegram_bot.send_error_alert("ORDER FAILED", f"Failed to sell {ticker}: {e}")
            return False

    async def get_signal(self, ticker: str) -> dict:
        async with self.semaphore:
            try:
                period = "60d"
                df_raw = await asyncio.to_thread(fetch_stock_data, ticker, period=period, interval=self.interval)
                if df_raw.empty: return {}
                sentiment = await asyncio.to_thread(fetch_news_sentiment, ticker)
                df_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe="hourly")
                if df_features.empty: return {}
                
                if not self._models_loaded:
                    async with self.model_lock:
                        if not self._models_loaded:
                            # Train on DAILY data for a full year of usable rows
                            # (15m data is capped at 60d by yfinance and loses most rows to rolling windows)
                            df_train_raw = await asyncio.to_thread(fetch_stock_data, ticker, period="365d", interval="1d")
                            df_train_features = await asyncio.to_thread(add_features, df_train_raw, current_sentiment=sentiment, timeframe="daily")
                            if len(df_train_features) > 100:
                                await asyncio.to_thread(self.predictor.train_models, df_train_features)
                                await asyncio.to_thread(self.predictor.save_models, self.models_dir)
                                self._models_loaded = True
                                logger.info(f"✔ Models trained on {len(df_train_features)} daily rows for {ticker}")
                    
                last_row = df_features.tail(1).copy()
                res = await asyncio.to_thread(self.predictor.infer_live, last_row)
                if res:
                    res["last_price"] = float(last_row['Close'].iloc[-1])
                    for col in ['RSI_14', 'MACD', 'Sentiment_Proxy']:
                        if col in last_row.columns: res[col] = float(last_row[col].iloc[-1])
                    ensemble = res.get("Ensemble Voter", {})
                    await self.db.log_signal(ticker, ensemble.get("prediction", 0), ensemble.get("confidence", 0.0), voter_split=ensemble.get("vote_split"), meta=res)
                return res
            except Exception as e:
                logger.error(f"Signal generation error for {ticker}: {e}")
                return {}

    def _print_status(self, all_signals: dict, account: dict):
        mode_prefix = "[PORTFOLIO] " if self.paper_mode else ""
        table = Table(title=f"[bold]{mode_prefix}Live Portfolio Status[/bold] | {get_now_ist().strftime('%H:%M:%S')}")
        table.add_column("Ticker", style="cyan"); table.add_column("Pos", style="white")
        table.add_column("Price", style="white"); table.add_column("Signal", style="white")
        table.add_column("Conf", style="white"); table.add_column("PnL%", style="white")
        for ticker in self.tickers:
            pos = self.positions.get(ticker); ltp = all_signals.get(ticker, {}).get("last_price", 0.0) 
            ens = all_signals.get(ticker, {}).get("Ensemble Voter", {})
            p_str = f"[bold green]{pos['qty']}[/bold green]" if pos else "-"
            pnl_str = "-"
            if pos:
                pnl = ((ltp - pos["entry_price"]) / pos["entry_price"]) * 100
                pnl_str = f"[{'green' if pnl>=0 else 'red'}]{pnl:+.2f}%[/{'green' if pnl>=0 else 'red'}]"
            v_str = "[bold green]BUY 🔼[/bold green]" if ens.get("prediction") == 1 else "[bold red]SELL 🔽[/bold red]" if ens.get("prediction") == 0 else "-"
            table.add_row(ticker, p_str, f"₹{ltp:,.2f}", v_str, f"{ens.get('confidence',0)*100:.1f}%", pnl_str)
        console.print(table)
        if self.shadow_positions:
            st = Table(title="👻 Shadow Portfolio Status")
            st.add_column("Ticker"); st.add_column("Type"); st.add_column("LTP"); st.add_column("PnL%")
            for t, p in self.shadow_positions.items():
                ltp = all_signals.get(t, {}).get("last_price", 0.0)
                pnl = ((ltp - p["entry_price"]) / p["entry_price"] if p.get("type")=="LONG" else (p["entry_price"]-ltp)/p["entry_price"]) * 100
                st.add_row(t, p.get("type"), f"₹{ltp:,.2f}", f"[{'green' if pnl>=0 else 'red'}]{pnl:+.2f}%")
            console.print(st)
        console.print(f"Cash: ₹{account.get('buying_power', 0):,.2f} | Total: ₹{account.get('portfolio_value', 0):,.2f}\n")

    async def _trigger_daily_report(self, account_info: dict):
        try:
            p_type = "PAPER" if self.paper_mode else "LIVE"
            stats = await self.db.get_daily_stats(p_type)
            final_net_worth = account_info.get('portfolio_value', 100000.0)
            opening_bal = await self.db.get_opening_balance(p_type) or final_net_worth
            daily_return_val = final_net_worth - opening_bal
            stats.update({'net_worth': final_net_worth, 'total_pnl_val': stats.get('total_pnl_val', 0.0), 'unrealized_pnl': daily_return_val - stats.get('total_pnl_val', 0.0), 'total_pnl_perc': (daily_return_val/opening_bal*100) if opening_bal>0 else 0.0})
            
            shadow_stats = await self.db.get_daily_stats("SHADOW")
            shadow_equity = await self._calculate_shadow_equity()
            shadow_opening = await self.db.get_opening_balance("SHADOW") or shadow_equity
            s_return = shadow_equity - shadow_opening
            shadow_stats.update({'net_worth': shadow_equity, 'total_pnl_val': shadow_stats.get('total_pnl_val', 0.0), 'unrealized_pnl': s_return - shadow_stats.get('total_pnl_val', 0.0), 'total_pnl_perc': (s_return/shadow_opening*100) if shadow_opening>0 else 0.0})
            
            await telegram_bot.send_daily_report(stats, shadow_stats)
        except Exception as e: logger.error(f"Report failed: {e}")

    async def _evaluate_ticker(self, ticker: str) -> dict:
        await asyncio.sleep(random.uniform(0, 2))
        sig = await self.get_signal(ticker)
        if sig:
            ens = sig.get("Ensemble Voter", {})
            p = await self.get_live_price(ticker)
            if p > 0:
                if ens.get("prediction") == 1: await self._execute_shadow_buy(ticker, p, ens.get("confidence", 0))
                elif ens.get("prediction") == 0: await self._execute_shadow_short(ticker, p, ens.get("confidence", 0))
            await asyncio.sleep(1.5)
            return sig
        return {}

    async def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Portfolio Scanner for {', '.join(self.tickers)}...[/bold blue]")
        while self.running:
            try:
                if not self.db.pool: await self.db.connect(); await self._load_states_from_db()
                if not await self.check_system_health(): await self._interruptible_sleep(60); continue
                
                account = await self.get_account_info()
                current_prices = await self.get_bulk_prices()
                
                now = get_now_ist()
                if is_market_open() and now.hour == 9 and now.minute >= 16 and self.last_heartbeat_date != now.date():
                    p_type = "PAPER" if self.paper_mode else "LIVE"
                    msg = f"✅ <b>SYSTEM ONLINE</b>\nScanning {len(self.tickers)} stocks.\nMode: {p_type}"
                    await telegram_bot.send_message(msg)
                    self.last_heartbeat_date = now.date()

                results = await asyncio.gather(*[self._evaluate_ticker(t) for t in self.tickers])
                all_signals = {t: s for t, s in zip(self.tickers, results) if s}
                for t, s in all_signals.items(): s["last_price"] = current_prices.get(t, 0.0)

                await self._update_managed_positions(prices=current_prices)
                await self._update_shadow_positions(prices=current_prices)
                self._print_status(all_signals, account)
                
                if is_market_open() or run_once:
                    for t, sig in all_signals.items():
                        ens = sig.get("Ensemble Voter", {})
                        if ens.get("is_confident") and ens.get("prediction") == 1 and not self.positions.get(t):
                            await self.place_buy_order(t, current_price=sig.get("last_price", 0.0), confidence=ens.get("confidence", 0.0))
                            account = await self.get_account_info()
                
                await self.db.log_portfolio_state(account["portfolio_value"], account["cash"], 0.0, "PAPER" if self.paper_mode else "LIVE")
                await self.db.log_portfolio_state(await self._calculate_shadow_equity(), self.shadow_cash, 0.0, "SHADOW")

                if self.last_hourly_summary_time is None or (now - self.last_hourly_summary_time).total_seconds() >= 3600:
                    if is_market_open():
                        await telegram_bot.send_hourly_summary(account["portfolio_value"], await self._calculate_shadow_equity(), await self.db.get_all_daily_trades(), current_prices)
                        self.last_hourly_summary_time = now

                if run_once: break
                if is_market_open():
                    self.market_was_open = True
                    await self._interruptible_sleep(self.check_interval)
                else:
                    if self.market_was_open: await self._trigger_daily_report(account); self.market_was_open = False
                    await self._interruptible_sleep(seconds_until_next_open())
            except Exception as e:
                logger.error(f"Loop error: {e}"); await asyncio.sleep(60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default="RELIANCE")
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--cron", action="store_true")
    args = parser.parse_args()
    trader = LiveTrader([t.strip() for t in args.tickers.split(",")], paper_mode=args.paper)
    asyncio.run(trader.run(run_once=args.cron))
