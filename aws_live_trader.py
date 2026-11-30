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
    get_kotak_client,
    get_now_ist,
    get_market_start_time,
    is_market_open,
    seconds_until_next_open,
    get_flattrade_client,
    get_token_info,
    IST, is_market_holiday
)

from dotenv import load_dotenv
load_dotenv(override=True)

from src.analysis.charges import calculate_indian_equity_charges, get_net_proceeds
BROKER = os.getenv("BROKER", "KOTAK").upper()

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
MAX_DAILY_DRAWDOWN_PCT = 0.05
# NOTE: Leverage, Profit Targets, and Trailing Stops are now dynamically handled
# by the Adaptive Risk Engine (get_adaptive_params) to scale with account size.

ET_TZ = pytz.timezone("Asia/Kolkata")

TICKER_SECTORS = {
    # IT & Electronics
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "PERSISTENT": "IT", "COFORGE": "IT", "DIXON": "ELECTRONICS",
    # Banking & Financial Services
    "HDFCBANK": "BANKING", "ICICIBANK": "BANKING", "SBIN": "BANKING", "PNB": "BANKING", "IDFCFIRSTB": "BANKING",
    "KOTAKBANK": "BANKING", "AXISBANK": "BANKING", "BAJFINANCE": "FINANCE", "IRFC": "FINANCE", "RECLTD": "FINANCE", "PFC": "FINANCE",
    # Defense & Capital Goods
    "BEL": "DEFENSE", "HAL": "DEFENSE", "SIEMENS": "CAPGOODS", "BHEL": "CAPGOODS",
    # Retail / Consumer
    "TRENT": "CONSUMER", "ZOMATO": "CONSUMER",
    # Metals & Mining
    "TATASTEEL": "METALS", "HINDALCO": "METALS", "JSWSTEEL": "METALS",
    # Power & Utilities
    "TATAPOWER": "POWER", "NTPC": "POWER", "NHPC": "POWER", "SUZLON": "POWER",
    # Oil & Gas & Resources
    "RELIANCE": "ENERGY_OIL", "ONGC": "ENERGY_OIL", "COALINDIA": "ENERGY_OIL", "IOC": "ENERGY_OIL", "GAIL": "ENERGY_OIL",
    # Auto
    "M&M": "AUTO", "TATAMOTORS": "AUTO",
    # Pharma
    "SUNPHARMA": "PHARMA",
    # Infrastructure & Telecom
    "LT": "INFRA", "GMRINFRA": "INFRA", "RVNL": "INFRA", "ADANIENT": "INFRA", "BHARTIARTL": "TELECOM"
}

KOTAK_SYMBOL_MAP = {
    "GMRINFRA": "GMRP&UI",
    "TATAMOTORS": "TATAMOTORS",
    "M&M": "M&M",
}

def get_kotak_trading_symbol(ticker: str) -> str:
    """Resolves NSE ticker symbols to valid Kotak Neo trading symbols (e.g. GMRINFRA -> GMRP&UI-EQ)."""
    mapped = KOTAK_SYMBOL_MAP.get(ticker, ticker)
    return f"{mapped}-EQ" if not mapped.endswith("-EQ") else mapped

class LiveTrader:
    def __init__(self, tickers: list, paper_mode: bool = False):
        self.ticker_map = {
            "INFOSYS": "INFY",
            "TATA MOTORS": "TATAMOTORS",
            "TATAMOTORS": "TATAMOTORS",
            "TTM": "TATAMOTORS",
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
        self.interval = "1h" # 1-Hour Candlesticks for Quantitative Swing Momentum
        self.last_heartbeat_date = None
        self.last_reset_date = None
        self.last_hourly_summary_time = None
        self.last_exit_times = {} # {ticker: datetime}
        self.daily_stopped_tickers = set() # Tickers that hit stop-loss today (banned for rest of day)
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
            
        # Load broker config
        self.broker = BROKER
        self.paper_mode = paper_mode  # Must be set before any method that references it
        
        try:
            if not paper_mode:
                self.client = self._get_broker_client()
                if not self.client:
                    raise Exception("Broker client setup returned None")
        except Exception as e:
            logger.error(f"Failed to connect to Broker API: {e}")
            console.print("[bold red]CRITICAL: Failed to connect to Broker API. Check .env credentials.[/bold red]")
            sys.exit(1)
            
        self.predictors = {t: MarketPredictor(params={"ticker": t, "skip_dl": True}) for t in self.tickers}
        self.models_dir = "models/live_trader"
        self.models_loaded_status = {t: False for t in self.tickers}
        
        # Set to 7000 for the new testing phase
        self.virtual_cash = 7000.0 if paper_mode else 0.0
        self.shadow_cash = 10000.0
        self.positions = {}
        self.shadow_positions = {}
        self.model_weights = {} # Adaptive weights {model_name: float}
        self.running = True
        self.market_was_open = False
        self.last_hourly_summary_time = None 
        self.last_heartbeat_date = None
        self.opening_balance = None
        self.shadow_opening_balance = None
        self.paper_circuit_broken_date = None
        self.shadow_circuit_broken_date = None
        self.daily_profit_locked = False
        self.daily_profit_locked_date = None
        self.last_preflight_date = None
        self.last_reconcile_date = None
        
        self.db = DBManager()
        self.state_file = "paper_portfolio_state.json"
        self.log_file = "paper_portfolio_trades.csv"
        self.shadow_state_file = "shadow_portfolio_state.json"
        self.shadow_log_file = "logs/shadow_results.csv"
        os.makedirs("logs", exist_ok=True)
        
        self.semaphore = asyncio.Semaphore(1)
        self.model_lock = asyncio.Lock()
        self.shutdown_event = asyncio.Event()
        self._setup_signal_handlers()
        
        self.market_regime = "NORMAL"
        self.nifty_change_pct = 0.0
        
        # WebSocket Storage
        self.live_ws_prices = {}
        
        # Pre-load Models
        loaded_count = 0
        for t in self.tickers:
            t_dir = os.path.join(self.models_dir, t)
            scaler_path = os.path.join(t_dir, "scaler.pkl")
            
            if os.path.exists(scaler_path):
                try:
                    self.predictors[t].load_models(t_dir)
                    self.models_loaded_status[t] = True
                    loaded_count += 1
                except Exception as e:
                    logger.warning(f"Failed to load cached models for {t}: {e}")
        console.print(f"[green]✔ Persistent Models Loaded for {loaded_count}/{len(self.tickers)} tickers.[/green]")

    def get_adaptive_params(self, portfolio_value: float) -> dict:
        """
        Adaptive Risk Engine (Quantitative Swing Momentum):
        - Leverage: 1 (Cash only: zero overnight margin call risk, zero financing interest)
        - Max Allocation: 0.92 (Concentrated Sniper deployment into top breakout setup)
        - Reward-to-Risk: 3:1 Asymmetric (+5.50% Target vs -1.80% Stop Loss)
        - Trailing Stop: Lock True Breakeven once in profit by +1.80%, with 1.20% callback trail
        """
        return {
            "leverage": 1,                   # 1x Cash Delivery (Zero borrowed margin)
            "max_alloc": 0.92,               # Deploy ~92% into top high-conviction setup
            "tp_pct": 0.0550,                # +5.50% Take Profit
            "sl_pct": 0.0180,                # -1.80% Stop Loss (3:1 R:R)
            "trail_activation_pct": 0.0180,  # Lock breakeven (covering full DP + STT fees) at +1.80% gain
            "trail_callback_pct": 0.0120     # 1.20% trailing stop callback
        }

    def _get_broker_client(self, force_new=False):
        if self.broker == "FLATTRADE":
            return get_flattrade_client(force_new=force_new)
        else:
            return get_kotak_client(force_new=force_new)

    def _setup_signal_handlers(self):
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(self._shutdown(s)))
        except (NotImplementedError, RuntimeError):
            pass

    def _on_ws_message(self, message):
        """Callback for Kotak NeoWebSocket."""
        try:
            if isinstance(message, list):
                for item in message:
                    if 'tk' in item and 'ltp' in item:
                        # tk is the token
                        token = str(item['tk'])
                        price = float(item['ltp'])
                        # find ticker for this token
                        for t, info in self.angel_info.items():
                            if str(info.get("token")) == token:
                                self.live_ws_prices[t] = price
                                break
        except Exception as e:
            logger.debug(f"WS Parse Error: {e}")

    def _on_ws_error(self, message):
        logger.debug(f"Kotak WebSocket Error: {message}")

    def _start_websocket_sidecar(self):
        """Starts the Kotak Neo WebSocket in a background thread."""
        if self.broker == "FLATTRADE":
            return
        try:
            tokens_to_subscribe = []
            for t, info in self.angel_info.items():
                if info.get("token"):
                    tokens_to_subscribe.append({
                        "instrument_token": str(info["token"]), 
                        "exchange_segment": "nse_cm"
                    })
            if not tokens_to_subscribe:
                return

            def ws_thread_target():
                try:
                    self.client.subscribe(instrument_tokens=tokens_to_subscribe)
                except Exception as e:
                    logger.error(f"WebSocket subscription failed: {e}")
            
            # Set callbacks
            self.client.on_message = self._on_ws_message
            self.client.on_error = self._on_ws_error
            import threading
            ws_thread = threading.Thread(target=ws_thread_target, daemon=True)
            ws_thread.start()
            logger.info("🟢 Kotak WebSocket Sidecar Started.")
        except Exception as e:
            logger.error(f"Failed to start WebSocket Sidecar: {e}")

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
        # Now handled individually during Pre-load loop in __init__
        pass

    def _load_paper_state(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    state = json.load(f)
                    self.virtual_cash = float(state.get("virtual_cash", 7000.0))
                    self.positions = state.get("positions", {})
                console.print("[green]✔ Resumed previous Paper Portfolio State![/green]")
            except Exception as e:
                logger.error(f"Failed to load paper state: {e}")
                
    async def _save_paper_state(self):
        """Portfolio state is logged to DB every loop, so this is now redundant but kept for API compatibility."""
        pass

    async def _save_shadow_state(self):
        """Portfolio state is logged to DB every loop, so this is now redundant but kept for API compatibility."""
        pass

    def _build_position_dict(self, t: dict, existing: dict = None) -> dict:
        """Builds/updates an open position dict while preserving dynamic intraday/ratchet flags."""
        existing = existing or {}
        entry_price = float(t['entry_price'])
        sl = float(t['stop_loss']) if t.get('stop_loss') else None
        tp = float(t['take_profit']) if t.get('take_profit') else None
        is_intraday = existing.get("is_intraday", t['type'] == "SHORT")
        inferred_locked = (
            sl is not None and (
                (t['type'] == "SHORT" and sl < entry_price) or
                (t['type'] == "LONG" and sl > entry_price)
            )
        )
        pos = {
            "id": t['id'],
            "qty": int(t['qty']),
            "entry_price": entry_price,
            "type": t['type'],
            "sl": sl,
            "tp": tp,
            "entry_time": t['entry_time'],
            "entry_charges": float(t['entry_charges']) if t.get('entry_charges') else 0.0,
            "best_price": float(t['best_price']) if t.get('best_price') is not None else entry_price,
            "leverage": int(t['leverage']) if t.get('leverage') else 3,
            "sl_order_id": t.get('sl_order_id'),
            "is_intraday": is_intraday,
            "breakeven_locked": existing.get("breakeven_locked", inferred_locked),
            "expense_lock_pct": existing.get("expense_lock_pct", 0.0045 if is_intraday else 0.0180),
            "atr_trail_pct": existing.get("atr_trail_pct", 0.0050 if is_intraday else 0.0120),
            "variety": existing.get("variety", "SMART_LIMIT"),
        }
        if "ltp" in existing:
            pos["ltp"] = existing["ltp"]
        return pos

    async def _load_states_from_db(self):
        try:
            # Load Ticker Tokens from DB (Manual Override)
            db_tickers = await self.db.get_all_tickers()
            for t_info in db_tickers:
                symbol = t_info['symbol']
                token = t_info['token']
                if symbol in self.tickers and token:
                    asym = f"{symbol}-EQ" if not symbol.endswith("-EQ") else symbol
                    self.angel_info[symbol] = {"symbol": asym, "token": token}
                    logger.info(f"DB SYNC: Loaded {symbol} token {token} from database.")

            # Dynamic Token Resolution via Flattrade searchscrip for any remaining tickers
            if self.broker == "FLATTRADE" and self.client:
                for symbol in self.tickers:
                    if symbol not in self.angel_info or not self.angel_info[symbol].get("token"):
                        try:
                            res = await asyncio.to_thread(self.client.searchscrip, "NSE", symbol)
                            if res and isinstance(res, dict) and res.get("stat") == "Ok":
                                for val in res.get("values", []):
                                    if val.get("tsym") == f"{symbol}-EQ" or val.get("symname") == symbol:
                                        tok = val.get("token")
                                        if tok:
                                            asym = f"{symbol}-EQ"
                                            self.angel_info[symbol] = {"symbol": asym, "token": tok}
                                            await self.db.update_ticker_token(symbol, str(tok))
                                            logger.info(f"FLATTRADE AUTO-RESOLVE: Mapped {symbol} -> Token {tok}")
                                            break
                        except Exception as e:
                            logger.warning(f"Could not auto-resolve Flattrade token for {symbol}: {e}")

            portfolio_type = "PAPER" if self.paper_mode else "LIVE"
            paper_bal = await self.db.get_true_balance(portfolio_type)
            if paper_bal is not None:
                self.virtual_cash = paper_bal
            else:
                await self.db.log_portfolio_state(self.virtual_cash, self.virtual_cash, 0.0, portfolio_type)
                
            paper_trades = await self.db.get_active_trades(portfolio_type)
            self.positions = {}
            for t in paper_trades:
                sym = t['symbol']
                if sym in self.positions:
                    logger.warning(f"⚠️ Multiple active {portfolio_type} positions found for {sym}! Using latest.")
                self.positions[sym] = self._build_position_dict(t)
            
            shadow_bal = await self.db.get_true_balance("SHADOW")
            if shadow_bal is not None:
                self.shadow_cash = shadow_bal
            else:
                await self.db.log_portfolio_state(self.shadow_cash, self.shadow_cash, 0.0, "SHADOW")
                
            shadow_trades = await self.db.get_active_trades("SHADOW")
            self.shadow_positions = {}
            for t in shadow_trades:
                sym = t['symbol']
                if sym in self.shadow_positions:
                    logger.warning(f"⚠️ Multiple active SHADOW positions found for {sym}! Using latest.")
                self.shadow_positions[sym] = {
                    "id": t['id'],
                    "qty": t['qty'],
                    "entry_price": t['entry_price'],
                    "type": t['type'],
                    "entry_time": t['entry_time'],
                    "entry_charges": t.get('entry_charges', 0),
                    "best_price": t.get('best_price', t['entry_price']),
                    "leverage": t.get('leverage', 3)
                }
            
            logger.info(f"✔ Recovery Complete: Loaded {len(self.positions)} Paper and {len(self.shadow_positions)} Shadow positions from DB.")
            if self.shadow_positions:
                logger.info(f"Open Shadow Tickers: {list(self.shadow_positions.keys())}")
        except Exception as e:
            logger.error(f"Failed to load state from DB: {e}")

    async def _calculate_shadow_equity(self):
        equity = self.shadow_cash
        for t, pos in self.shadow_positions.items():
            # Robust price fetching: Never use 0.0 if we have an entry price
            price = pos.get('ltp')
            if not price or price <= 0:
                price = pos['entry_price']
                
            qty = pos['qty']
            
            entry_val = pos['entry_price'] * qty

            pos_leverage = pos.get('leverage', 3)
            margin_blocked = entry_val / pos_leverage
            
            if pos.get('type', 'LONG') == 'LONG':
                net_val = get_net_proceeds(qty, price, side="SELL", is_intraday=True, broker=self.broker)
                # Liquidation value = Cash back after covering debt (Value - Borrowed)
                equity += (net_val - (entry_val - margin_blocked))
            else:
                net_cost_to_cover = get_net_proceeds(qty, price, side="BUY", is_intraday=True, broker=self.broker)
                # Liquidation value = Margin back + (Entry_Value - Cost_to_Cover)
                equity += (margin_blocked + (entry_val - net_cost_to_cover))
        return equity

    async def _execute_shadow_buy(self, ticker: str, price: float, confidence: float, meta: dict = None):
        if ticker in self.shadow_positions: return
        equity = await self._calculate_shadow_equity()
        params = self.get_adaptive_params(equity)
        max_alloc = params["max_alloc"]
        leverage = params["leverage"]
        
        # --- ATR TRAILING STOP ---
        atr_trail_pct = params["trail_callback_pct"]
        if meta and "ATR_14" in meta:
            atr = float(meta["ATR_14"])
            raw_atr_trail = (atr * 0.5) / price
            atr_trail_pct = max(0.0035, min(0.015, raw_atr_trail))
        
        allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
        dollar_amount = (equity * leverage) * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: return
        
        res = calculate_indian_equity_charges(qty, price, "BUY", True, broker=self.broker)
        margin_required = (qty * price) / leverage
        self.shadow_cash -= (margin_required + res["total"])
        trade_id = await self.db.save_trade(ticker, "LONG", price, qty, "SHADOW", entry_charges=res["total"])
        
        self.shadow_positions[ticker] = {
            "id": trade_id,
            "type": "LONG",
            "qty": qty,
            "entry_price": price,
            "best_price": price,
            "entry_time": get_now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence,
            "leverage": leverage,
            "atr_trail_pct": atr_trail_pct
        }
        console.print(f"[bold cyan]👻 SHADOW BUY [LONG] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold cyan]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW BUY", price, confidence, "AI SIGNAL")
        await self._save_shadow_state()

    async def _execute_shadow_short(self, ticker: str, price: float, confidence: float, meta: dict = None):
        if ticker in self.shadow_positions: return
        equity = await self._calculate_shadow_equity()
        params = self.get_adaptive_params(equity)
        max_alloc = params["max_alloc"]
        leverage = params["leverage"]
        
        # --- ATR TRAILING STOP ---
        atr_trail_pct = params["trail_callback_pct"]
        if meta and "ATR_14" in meta:
            atr = float(meta["ATR_14"])
            raw_atr_trail = (atr * 0.5) / price
            atr_trail_pct = max(0.0035, min(0.015, raw_atr_trail))
        
        allocation_pct = max(0.05, (confidence - 0.5) * 2.0 * max_alloc)
        dollar_amount = (equity * leverage) * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: return
        
        res = calculate_indian_equity_charges(qty, price, "SELL", True, broker=self.broker)
        margin_required = (qty * price) / leverage
        self.shadow_cash -= (margin_required + res["total"])
        trade_id = await self.db.save_trade(ticker, "SHORT", price, qty, "SHADOW", entry_charges=res["total"])
        
        self.shadow_positions[ticker] = {
            "id": trade_id,
            "type": "SHORT",
            "qty": qty,
            "entry_price": price,
            "best_price": price,
            "entry_time": get_now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": confidence,
            "leverage": leverage,
            "atr_trail_pct": atr_trail_pct
        }
        console.print(f"[bold red]👻 SHADOW SHORT [SHORT] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold red]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW SHORT", price, confidence, "AI SIGNAL")
        await self._save_shadow_state()

    async def _execute_shadow_sell(self, ticker: str, price: float, reason: str = "SIGNAL"):
        pos = self.shadow_positions.get(ticker)
        if not pos: return
        
        qty = pos["qty"]
        pos_type = pos.get("type", "LONG")
        entry_price = pos["entry_price"]
        
        if price <= 0:
            price = pos.get("ltp")
            if not price or price <= 0:
                logger.error(f"Cannot exit {ticker} shadow position. No valid price available.")
                return
            logger.warning(f"Using last known LTP fallback for {ticker} shadow exit.")
            
        if pos_type == "LONG":
            pnl = (price - entry_price) / entry_price if entry_price > 0 else 0.0
            res = calculate_indian_equity_charges(qty, price, "SELL", True, broker=self.broker)
            
            # 1. Calculate Debt (the other portion of entry value that wasn't margin)
            pos_leverage = pos.get("leverage", 3)
            margin_blocked = (qty * entry_price) / pos_leverage
            debt = (qty * entry_price) - margin_blocked
            
            # 2. Add net proceeds minus debt to cash
            # Cash back = (Sell_Value - Exit_Charges) - Debt
            self.shadow_cash += ((qty * price - res["total"]) - debt)
            net_pnl_val = (qty * price - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
        else:
            # 1. Release Margin
            pos_leverage = pos.get("leverage", 3)
            margin_blocked = (qty * entry_price) / pos_leverage
            self.shadow_cash += margin_blocked
            # 2. Add Net PnL (Short: (Entry_Value - Exit_Value) - Exit_Charges)
            res = calculate_indian_equity_charges(qty, price, "BUY", True, broker=self.broker)
            pnl = (entry_price - price) / entry_price if entry_price > 0 else 0.0
            net_pnl = (qty * (entry_price - price)) - res["total"]
            self.shadow_cash += net_pnl
            net_pnl_val = net_pnl - pos.get("entry_charges", 0)
            
        await self.db.close_trade(pos["id"], price, pnl, exit_charges=res["total"], net_pnl_val=net_pnl_val)
        del self.shadow_positions[ticker]
        self.last_exit_times[ticker] = get_now_ist()
        await self.db.set_state("last_exit_times", {k: v.strftime("%Y-%m-%d %H:%M:%S") for k, v in self.last_exit_times.items()})
        
        console.print(f"[bold yellow]👻 SHADOW EXIT {ticker} at ₹{price:.2f} | PnL: {pnl*100:.2f}% | Reason: {reason}[/bold yellow]")
        await telegram_bot.send_trade_alert(ticker, f"SHADOW EXIT ({reason})", price, pnl)
        await self._save_shadow_state()

    async def _update_shadow_positions(self, prices: dict = None):
        for ticker in list(self.shadow_positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.shadow_positions[ticker]
            pos['ltp'] = current_price
            entry_price = pos["entry_price"]
            if pos.get("best_price") is None: pos["best_price"] = entry_price
            best_price = pos["best_price"]
            pos_type = pos.get("type", "LONG")
            
            if pos_type == "LONG":
                if current_price > best_price: 
                    pos["best_price"] = current_price
                    await self.db.update_best_price(pos["id"], current_price)
            else:
                if current_price < best_price: 
                    pos["best_price"] = current_price
                    await self.db.update_best_price(pos["id"], current_price)
            
            best_price = pos["best_price"]
            pnl_pct = (current_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
            best_pnl_pct = (best_price - entry_price) / entry_price if entry_price > 0 and pos_type == "LONG" else (entry_price - best_price) / entry_price if entry_price > 0 else 0.0
            
            equity = await self._calculate_shadow_equity()
            params = self.get_adaptive_params(equity)
            
            if best_pnl_pct >= params["trail_activation_pct"]:
                callback_pct = abs(best_price - current_price) / best_price if best_price > 0 else 0.0
                current_trail_threshold = pos.get("atr_trail_pct", params["trail_callback_pct"])
                    
                if callback_pct >= current_trail_threshold:
                    # Fee awareness: Ensure trailing stop results in positive net profit (covers fees of ~0.11%)
                    if pnl_pct > 0.0015:
                        await self._execute_shadow_sell(ticker, current_price, reason="TRAILING STOP")
                        continue

            # Fee awareness: Ensure profit target actually covers roundtrip transaction charges
            if pnl_pct >= params["tp_pct"] and pnl_pct > 0.0015:
                await self._execute_shadow_sell(ticker, current_price, reason="PROFIT TARGET")
            elif pnl_pct <= -params["sl_pct"]:
                await self._execute_shadow_sell(ticker, current_price, reason="STOP LOSS")

    async def _modify_exchange_sl(self, ticker: str, new_sl_trigger: float):
        """Modifies an existing exchange-side Flattrade stop-loss order when trailing/locking profit."""
        pos = self.positions.get(ticker)
        sl_order_id = pos.get("sl_order_id") if pos else None
        if self.paper_mode or self.broker != "FLATTRADE" or not sl_order_id or not self.client:
            return
        try:
            rounded_sl = round(round(new_sl_trigger / 0.05) * 0.05, 2)
            resp = await self._retry_wrapper(
                self.client.modify_order,
                orderno=str(sl_order_id),
                exchange="NSE",
                tradingsymbol=f"{ticker}-EQ",
                newquantity=pos["qty"],
                newprice_type="SL-MKT",
                newprice=0.0,
                newtrigger_price=str(rounded_sl)
            )
            logger.info(f"🔄 Exchange SL order {sl_order_id} modified for {ticker} -> ₹{rounded_sl:.2f} | Resp: {resp}")
        except Exception as e:
            logger.warning(f"Failed to modify exchange SL order {sl_order_id} for {ticker}: {e}")

    async def _update_managed_positions(self, prices: dict = None, signals: dict = None):
        exchange_orders = {}
        if not self.paper_mode:
            try:
                if self.broker == "FLATTRADE":
                    res = await asyncio.to_thread(self.client.get_order_book)
                    if res and isinstance(res, list):
                        for o in res:
                            oid = o.get("norenordno")
                            if oid:
                                exchange_orders[oid] = o
                else:
                    res = await asyncio.to_thread(self.client.order_report)
                    if res and isinstance(res, dict) and "data" in res:
                        for o in res["data"]:
                            oid = o.get("orderid")
                            if oid:
                                exchange_orders[oid] = o
            except Exception as e:
                logger.error(f"Failed to fetch order book: {e}")

        for ticker in list(self.positions.keys()):
            current_price = (prices or {}).get(ticker) or await self.get_live_price(ticker)
            if current_price <= 0: continue
            
            pos = self.positions[ticker]
            pos['ltp'] = current_price
            variety = pos.get("variety", "PAPER")
            entry_price = pos["entry_price"]
            pos_type = pos.get("type", "LONG")
            qty = pos["qty"]

            # --- EXCHANGE STOP-LOSS CHECK ---
            sl_order_id = pos.get("sl_order_id")
            if sl_order_id and sl_order_id in exchange_orders:
                o_data = exchange_orders[sl_order_id]
                o_status = o_data.get("orderstatus", "").lower()
                if o_status in ["complete", "completed"]:
                    avg_price = float(o_data.get("averageprice", 0.0) or o_data.get("price", 0.0) or 0.0)
                    exit_price = avg_price if avg_price > 0 else (pos.get("sl") or current_price)
                    
                    if pos_type == "LONG":
                        pnl = (exit_price - entry_price) / entry_price
                        res = calculate_indian_equity_charges(qty, exit_price, "SELL", True, broker=self.broker)
                        net_pnl_val = (qty * exit_price - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
                    else:
                        pnl = (entry_price - exit_price) / entry_price
                        res = calculate_indian_equity_charges(qty, exit_price, "BUY", True, broker=self.broker)
                        net_pnl_val = (qty * entry_price - pos.get("entry_charges", 0)) - (qty * exit_price + res["total"])

                    await self.db.close_trade(pos["id"], exit_price, pnl, exit_charges=res["total"], net_pnl_val=net_pnl_val)
                    await telegram_bot.send_trade_alert(ticker, "LIVE SL TRIGGERED", exit_price, pnl)
                    del self.positions[ticker]
                    self.last_exit_times[ticker] = get_now_ist()
                    await self.db.set_state("last_exit_times", {k: v.strftime("%Y-%m-%d %H:%M:%S") for k, v in self.last_exit_times.items()})
                    self.daily_stopped_tickers.add(ticker)
                    await self.db.set_state("daily_stopped_tickers", list(self.daily_stopped_tickers))
                    await self.db.set_state("daily_stopped_date", str(get_now_ist().date()))
                    logger.warning(f"🚫 DAILY STOP-LOSS BLACKLIST: {ticker} stopped out via exchange SL. Blacklisted for the rest of today.")
                    self._save_paper_state()
                    continue
                elif o_status in ["cancelled", "rejected"]:
                    logger.warning(f"⚠️ Exchange stop-loss order {sl_order_id} for {ticker} is {o_status}! Position is now unprotected.")
                    pos["sl_order_id"] = None
                    await self.db.update_sl_order_id(pos["id"], None)
            
            # SL/TP logic based on position type
            sl = pos.get("sl")
            tp = pos.get("tp")
            
            account = await self.get_account_info()
            params = self.get_adaptive_params(account["portfolio_value"])
            
            # Signal Flip Logic (Exit ONLY if overwhelming opposite reversal signal appears)
            if signals and ticker in signals:
                sig = signals[ticker].get("Ensemble Voter", {})
                conf = sig.get("confidence", 0.0)
                pred = sig.get("prediction")
                
                # In Swing Delivery Trading, avoid dumping LONG CNC inside the ~0.50% DP+STT fee-bleed zone
                # unless reversal conviction is overwhelming (>= 90% and outside [-1.0%, +1.5%]).
                pnl_raw = (current_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - current_price) / entry_price
                if pos_type == "LONG" and pred == 0 and conf >= 0.90 and (pnl_raw >= 0.015 or pnl_raw <= -0.010):
                    logger.info(f"🔄 HIGH CONVICTION SIGNAL REVERSAL triggered for LONG {ticker} (Conf: {conf*100:.1f}%, PnL: {pnl_raw*100:.2f}%)")
                    await self.place_exit_order(ticker, reason="SIGNAL FLIP")
                    continue
                elif pos_type == "SHORT" and pred == 1 and conf >= 0.88:
                    logger.info(f"🔄 HIGH CONVICTION SIGNAL REVERSAL triggered for SHORT {ticker} (Conf: {conf*100:.1f}%, PnL: {pnl_raw*100:.2f}%)")
                    await self.place_exit_order(ticker, reason="SIGNAL FLIP")
                    continue
            
            if variety == "ROBO":
                is_sl = (current_price <= sl) if pos_type == "LONG" else (current_price >= sl)
                is_tp = (current_price >= tp) if pos_type == "LONG" else (current_price <= tp)
                
                if is_sl or is_tp:
                    reason = "STOP LOSS (Exchange)" if is_sl else "PROFIT TARGET (Exchange)"
                    pnl_pct = (current_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - current_price) / entry_price
                    await self.db.close_trade(pos["id"], current_price, pnl_pct)
                    console.print(f"[bold green]✔ ROBO CLOSED ({reason}): {ticker} @ ~₹{current_price:,.2f}[/bold green]")
                    await telegram_bot.send_trade_alert(ticker, f"BO EXIT ({reason})", current_price, pnl_pct)
                    del self.positions[ticker]
                    self._save_paper_state()
            else:
                if pos.get("best_price") is None: pos["best_price"] = entry_price
                if pos_type == "LONG":
                    if current_price > pos["best_price"]: 
                        pos["best_price"] = current_price
                        await self.db.update_best_price(pos["id"], current_price)
                    pnl_pct = (current_price - entry_price) / entry_price
                    best_pnl_pct = (pos["best_price"] - entry_price) / entry_price
                    is_sl = (current_price <= sl)
                    is_tp = (current_price >= tp)
                else: # SHORT
                    if current_price < pos["best_price"]: 
                        pos["best_price"] = current_price
                        await self.db.update_best_price(pos["id"], current_price)
                    pnl_pct = (entry_price - current_price) / entry_price
                    best_pnl_pct = (entry_price - pos["best_price"]) / entry_price
                    is_sl = (current_price >= sl)
                    is_tp = (current_price <= tp)
                
                best_price = pos["best_price"]
                is_intraday = pos.get("is_intraday", False)

                # =========================================================================
                # 1. INTRADAY MIS SHORT: PRECISION EXPENSE LOCKING & DYNAMIC PROFIT TARGETS
                # =========================================================================
                if pos_type == "SHORT" and is_intraday:
                    entry_charges = pos.get("entry_charges", 0.0)
                    exit_res = calculate_indian_equity_charges(qty, current_price, "BUY", is_intraday=True, broker=self.broker)
                    total_roundtrip_fees = entry_charges + exit_res["total"]
                    per_share_fee = (total_roundtrip_fees / qty) if qty > 0 else 0.10

                    # Dynamic expense lock trigger (typically +0.30% to +0.45% profit)
                    expense_lock_activation = pos.get("expense_lock_pct", 0.0035)

                    # --- EXPENSE LOCK TRIGGER ---
                    # As soon as the position drops enough to clear all round-trip expenses + small buffer:
                    if best_pnl_pct >= expense_lock_activation:
                        # For a SHORT, lock price must be BELOW entry price by the round-trip fee + ₹0.05
                        # This guarantees that if the market reverses, we exit at net-zero or slightly green!
                        expense_lock_price = round(round((entry_price - per_share_fee - 0.05) / 0.05) * 0.05, 2)

                        if not pos.get("breakeven_locked"):
                            pos["sl"] = expense_lock_price
                            pos["breakeven_locked"] = True
                            await self.db.update_trade_sl(pos["id"], expense_lock_price)
                            await self._modify_exchange_sl(ticker, expense_lock_price)
                            logger.info(f"🛡️ EXPENSE LOCKED for SHORT {ticker}: SL moved to ₹{expense_lock_price} (All expenses covered). Trade is now 100% RISK-FREE!")
                            await telegram_bot.send_message(
                                f"🛡️ <b>EXPENSE LOCKED (Risk-Free):</b> {ticker}\n"
                                f"Peak Drop: {best_pnl_pct*100:+.2f}%\n"
                                f"Stop locked at ₹{expense_lock_price} (Expenses covered + locked against trend reversal)."
                            )

                        # --- TWO-TIER DYNAMIC PROFIT RATCHET ---
                        # Protects 55% of peak gains at 1.5x lock, and tightens to 70% at 2.5x lock.
                        if best_pnl_pct >= (expense_lock_activation * 1.5):
                            ratchet_ratio = 0.70 if best_pnl_pct >= (expense_lock_activation * 2.5) else 0.55
                            gain_protect_pct = best_pnl_pct * ratchet_ratio
                            ratchet_price = round(round((entry_price * (1.0 - gain_protect_pct)) / 0.05) * 0.05, 2)
                            if ratchet_price < pos["sl"]:
                                pos["sl"] = ratchet_price
                                await self.db.update_trade_sl(pos["id"], ratchet_price)
                                await self._modify_exchange_sl(ticker, ratchet_price)
                                logger.info(f"📈 PROFIT RATCHET ({int(ratchet_ratio*100)}%) for SHORT {ticker}: SL tightened to ₹{ratchet_price} (Protecting {gain_protect_pct*100:.2f}% gain).")

                    # --- EXITS FOR INTRADAY MIS SHORT ---
                    if current_price >= pos["sl"]:
                        reason = "EXPENSE LOCK STOP" if pos.get("breakeven_locked") else "STOP LOSS"
                        logger.info(f"🛑 {reason} hit for SHORT {ticker} @ ₹{current_price:.2f} (SL: ₹{pos['sl']:.2f})")
                        await self.place_exit_order(ticker, reason=reason)
                        continue
                    elif current_price <= pos["tp"]:
                        logger.info(f"🎯 DYNAMIC PROFIT TARGET hit for SHORT {ticker} @ ₹{current_price:.2f} (TP: ₹{pos['tp']:.2f})")
                        await self.place_exit_order(ticker, reason="PROFIT TARGET")
                        continue

                # =========================================================================
                # 2. SWING CNC DELIVERY (LONG) POSITION MANAGEMENT
                # =========================================================================
                else:
                    # Once in profit by Trail Activation %, lock in True Breakeven
                    if best_pnl_pct >= params["trail_activation_pct"]:
                        if not pos.get("breakeven_locked"):
                            entry_charges = calculate_indian_equity_charges(qty, entry_price, "BUY", False, broker=self.broker)["total"]
                            exit_charges = calculate_indian_equity_charges(qty, entry_price, "SELL", False, broker=self.broker)["total"]
                            total_charges = entry_charges + exit_charges
                            per_share_charges = total_charges / qty if qty > 0 else 0.5
                            new_sl_trigger = round(round((entry_price + per_share_charges + 0.10) / 0.05) * 0.05, 2)

                            pos["sl"] = new_sl_trigger
                            pos["breakeven_locked"] = True
                            await self.db.update_trade_sl(pos["id"], new_sl_trigger)
                            await self._modify_exchange_sl(ticker, new_sl_trigger)
                            logger.info(f"🛡️ TRUE BREAKEVEN LOCKED for {ticker}: SL moved to {new_sl_trigger}")
                            await telegram_bot.send_message(f"🛡️ <b>BREAKEVEN LOCKED:</b> {ticker}\nSL moved to ₹{new_sl_trigger} to cover charges.")

                        # Profit Ratchet: Protect 55% of peak gain once >= 1.4x trail activation
                        if best_pnl_pct >= (params["trail_activation_pct"] * 1.4):
                            ratchet_price = round(round((entry_price * (1.0 + best_pnl_pct * 0.55)) / 0.05) * 0.05, 2)
                            if pos.get("sl") is None or ratchet_price > pos["sl"]:
                                pos["sl"] = ratchet_price
                                await self.db.update_trade_sl(pos["id"], ratchet_price)
                                await self._modify_exchange_sl(ticker, ratchet_price)
                                logger.info(f"📈 PROFIT RATCHET (55%) for LONG {ticker}: SL tightened to ₹{ratchet_price}")

                        # Dynamic Trailing Callback
                        callback_pct = abs(best_price - current_price) / best_price if best_price > 0 else 0.0
                        current_trail_threshold = pos.get("atr_trail_pct", params["trail_callback_pct"])
                        if callback_pct >= current_trail_threshold and pnl_pct > 0.0015:
                            logger.info(f"🛡️ TRAILING STOP triggered for {ticker} (Peak: {best_pnl_pct*100:.2f}%, Current: {pnl_pct*100:.2f}%)")
                            await self.place_exit_order(ticker, reason="TRAILING STOP")
                            continue

                    if is_sl:
                        await self.place_exit_order(ticker, reason="STOP LOSS")
                    elif is_tp:
                        if pnl_pct > 0.0015:
                            await self.place_exit_order(ticker, reason="PROFIT TARGET")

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
                    self.client = self._get_broker_client(force_new=True)
                
                if i == retries - 1: raise
                wait = delay * (2 ** i)
                logger.warning(f"Operation failed ({e}). Retrying in {wait}s...")
                await asyncio.sleep(wait)

    async def check_system_health(self) -> bool:
        try:
            if not self.db.pool: await self.db.connect()
            if not self.paper_mode and self.client is None:
                self.client = self._get_broker_client()
            if not self.paper_mode and not self.client:
                await telegram_bot.send_error_alert("CRITICAL: API REPAIR FAILED", "Bot could not re-authenticate automatically.", suggested_action="Check .env credentials")
                return False
            return True
        except Exception as e:
            logger.error(f"Self-heal monitor failed: {e}")
            return False

    async def get_account_info(self, prices: dict = None):
        if self.paper_mode:
            # Equity = Free Cash + Sum(Liquidation Value of Positions)
            equity = self.virtual_cash
            
            for ticker, pos in self.positions.items():
                ltp = (prices or {}).get(ticker) or await self.get_live_price(ticker)
                if ltp <= 0: ltp = pos['entry_price']
                
                qty = pos['qty']
                entry_val = pos['entry_price'] * qty

                pos_leverage = pos.get('leverage', 3)
                margin_blocked = entry_val / pos_leverage
                
                if pos['type'] == "LONG":
                    net_val = get_net_proceeds(qty, ltp, side="SELL", is_intraday=True, broker=self.broker)
                    equity += (net_val - (entry_val - margin_blocked))
                else:
                    net_cost_to_cover = get_net_proceeds(qty, ltp, side="BUY", is_intraday=True, broker=self.broker)
                    equity += (margin_blocked + (entry_val - net_cost_to_cover))
                    
            return {
                "cash": self.virtual_cash,
                "portfolio_value": equity,
                "buying_power": max(0, self.virtual_cash * self.get_adaptive_params(equity)["leverage"])
            }
        try:
            if not self.client:
                logger.warning(f"{self.broker} client is missing. Re-authenticating...")
                self.client = self._get_broker_client(force_new=True)
                if self.client:
                    self._start_websocket_sidecar()
                    
            if self.broker == "FLATTRADE":
                rms = self.client.get_limits() if self.client else {}
            else:
                rms = self.client.limits() if self.client else {}
            
            data = rms if isinstance(rms, dict) else {}
            
            # Check for invalid token data differently based on broker
            is_valid = True
            if self.broker == "FLATTRADE" and data.get("stat") == "Not_Ok":
                is_valid = False
            elif self.broker != "FLATTRADE" and 'Net' not in data:
                is_valid = False

            if not is_valid:
                logger.warning(f"{self.broker} limits API returned invalid data (token likely expired): {data}")
                logger.info(f"Attempting to re-authenticate with {self.broker}...")
                
                new_client = self._get_broker_client(force_new=True)
                if new_client:
                    self.client = new_client
                    logger.info("Re-authentication successful. Restarting WebSocket Sidecar...")
                    self._start_websocket_sidecar()
                    
                    if self.broker == "FLATTRADE":
                        rms = self.client.get_limits()
                    else:
                        rms = self.client.limits()
                    data = rms if isinstance(rms, dict) else {}
                else:
                    logger.error("Re-authentication failed. Operating with zero cash.")
            
            if self.broker == "FLATTRADE":
                cash = float(data.get('cash', 0) or 0)
            else:
                cash = float(data.get('Net', 0) or 0)

            holdings_map = {}
            unsettled_sell_credit = 0.0
            if self.broker == "FLATTRADE" and self.client:
                try:
                    holdings_res = await asyncio.to_thread(self.client.get_holdings)
                    if isinstance(holdings_res, list):
                        for h in holdings_res:
                            sym = None
                            for exch_item in h.get('exch_tsym', []):
                                raw_sym = exch_item.get('tsym', '').replace('-EQ', '')
                                if exch_item.get('exch') == 'NSE':
                                    sym = raw_sym
                                    break
                                elif not sym:
                                    sym = raw_sym
                            if not sym:
                                continue
                            hold_qty = int(float(h.get('holdqty', 0) or 0))
                            btst_qty = int(float(h.get('btstqty', 0) or 0))
                            used_qty = int(float(h.get('usedqty', 0) or 0))
                            active_h_qty = max(0, hold_qty + btst_qty - used_qty)
                            if active_h_qty > 0:
                                holdings_map[sym] = active_h_qty
                            sell_amt = float(h.get('sell_amt', 0) or 0)
                            if used_qty > 0 and sell_amt > 0 and sym not in self.positions:
                                est_sell_fee = calculate_indian_equity_charges(
                                    used_qty, sell_amt / used_qty, side="SELL", is_intraday=False, broker=self.broker
                                )["total"]
                                unsettled_sell_credit += max(0.0, sell_amt - est_sell_fee)
                except Exception as he:
                    logger.debug(f"Could not fetch Flattrade holdings for equity calc: {he}")
            
            # Robust mathematical equity calculation (identical to Paper and Shadow logic)
            equity = cash + unsettled_sell_credit
            for ticker, pos in self.positions.items():
                ltp = (prices or {}).get(ticker) or await self.get_live_price(ticker)
                if ltp <= 0: ltp = pos['entry_price']
                
                qty = pos['qty']
                entry_val = pos['entry_price'] * qty
                pos_leverage = pos.get('leverage', 3)
                margin_blocked = entry_val / pos_leverage
                
                if pos.get('type', 'LONG') == 'LONG':
                    net_val = get_net_proceeds(qty, ltp, side="SELL", is_intraday=False, broker=self.broker)
                    if self.broker == "FLATTRADE":
                        if ticker in holdings_map or cash < entry_val:
                            equity += net_val
                        else:
                            equity += (net_val - entry_val)
                    else:
                        equity += (net_val - (entry_val - margin_blocked))
                else:
                    net_cost_to_cover = get_net_proceeds(qty, ltp, side="BUY", is_intraday=True, broker=self.broker)
                    if self.broker == "FLATTRADE":
                        equity += (entry_val - net_cost_to_cover)
                    else:
                        equity += (margin_blocked + (entry_val - net_cost_to_cover))

            leverage = self.get_adaptive_params(equity)["leverage"]
            return {"cash": cash, "portfolio_value": equity, "buying_power": cash * leverage}
        except Exception as e:
            logger.error(f"Failed to fetch account info: {e}")
            return {"cash": 0, "buying_power": 0, "portfolio_value": 0}

    async def get_live_price(self, ticker: str) -> float:
        # 1. Check WebSocket Sidecar first (Instant)
        if ticker in self.live_ws_prices and self.live_ws_prices[ticker] > 0:
            return self.live_ws_prices[ticker]
            
        # 2. Fallback to REST API polling
        import yfinance as yf
        try:
            info = self.angel_info.get(ticker)
            if not info: return 0.0
            await asyncio.sleep(0.35) # Rate limit
            if self.broker == "FLATTRADE":
                res = await asyncio.to_thread(self.client.get_quotes, "NSE", str(info["token"]))
                if res and isinstance(res, dict) and "lp" in res:
                    price = float(res.get('lp', 0.0))
                    if price > 0: return price
                # Auto-heal stale token via searchscrip once before falling back
                try:
                    sc = await asyncio.to_thread(self.client.searchscrip, "NSE", f"{ticker}-EQ")
                    if sc and isinstance(sc, dict) and sc.get("stat") == "Ok":
                        for val in sc.get("values", []):
                            if val.get("tsym") == f"{ticker}-EQ" or val.get("symname") == ticker:
                                new_tok = val.get("token")
                                if new_tok and str(new_tok) != str(info["token"]):
                                    info["token"] = str(new_tok)
                                    await self.db.update_ticker_token(ticker, str(new_tok))
                                    logger.info(f"🔧 FLATTRADE TOKEN HEALED: {ticker} -> {new_tok}")
                                    res2 = await asyncio.to_thread(self.client.get_quotes, "NSE", str(new_tok))
                                    if res2 and isinstance(res2, dict) and "lp" in res2:
                                        price2 = float(res2.get('lp', 0.0))
                                        if price2 > 0: return price2
                                break
                except Exception as te:
                    logger.debug(f"Token heal skipped for {ticker}: {te}")
            else:
                # Kotak NeoAPI live price fetch
                payload = [{"instrument_token": str(info["token"]), "exchange_segment": "nse_cm"}]
                res = await asyncio.to_thread(self.client.quotes, instrument_tokens=payload)
                if res and isinstance(res, list) and len(res) > 0:
                    price = float(res[0].get('ltp', 0.0))
                    if price > 0: return price
                
            # TRADINGVIEW FALLBACK
            logger.warning(f"Kotak LTP missing or 0.0 for {ticker}. Attempting TradingView fallback...")
            try:
                from tvDatafeed import TvDatafeed, Interval
                tv = TvDatafeed()
                tv_ticker = ticker.replace('.NS', '')
                df_tv = tv.get_hist(symbol=tv_ticker, exchange="NSE", interval=Interval.in_1_minute, n_bars=1)
                if df_tv is not None and not df_tv.empty:
                    price = float(df_tv['close'].iloc[-1])
                    if price > 0:
                        logger.info(f"TradingView fallback success for {ticker}: ₹{price:.2f}")
                        return price
            except Exception as e:
                logger.error(f"TradingView fallback failed for {ticker}: {e}")

            # YFINANCE FALLBACK
            logger.warning(f"TradingView failed. Attempting yfinance fallback for {ticker}...")
            yf_ticker = f"{ticker}.NS" if "." not in ticker else ticker
            ticker_obj = yf.Ticker(yf_ticker)
            
            fast_info = getattr(ticker_obj, 'fast_info', None)
            if fast_info and 'lastPrice' in fast_info:
                price = fast_info['lastPrice']
                if price > 0:
                    logger.info(f"yfinance fast_info fallback success for {ticker}: ₹{price:.2f}")
                    return float(price)
            
            df = await asyncio.to_thread(ticker_obj.history, period="1d", interval="1m")
            if not df.empty and 'Close' in df.columns:
                price = float(df['Close'].iloc[-1])
                logger.info(f"yfinance 1m-history fallback success for {ticker}: ₹{price:.2f}")
                return price
            return 0.0
        except Exception as e:
            logger.error(f"Error getting live price for {ticker}: {e}")
            try:
                yf_ticker = f"{ticker}.NS" if "." not in ticker else ticker
                df = await asyncio.to_thread(yf.Ticker(yf_ticker).history, period="1d", interval="1m")
                if not df.empty and 'Close' in df.columns:
                    return float(df['Close'].iloc[-1])
            except:
                pass
            return 0.0

    async def get_bulk_prices(self) -> dict:
        prices = {}
        for ticker in self.tickers:
            price = await self.get_live_price(ticker)
            if price > 0: prices[ticker] = price
        return prices

    async def _limit_chaser(self, ticker: str, side: str, qty: int, product_type: str = "C", max_retries: int = 3) -> str:
        """
        Attempts to fill an order using a Limit Chaser strategy.
        Places a LIMIT order at LTP and moves it if not filled.
        """
        logger.warning(f"Limit Chaser disabled. Placing direct MARKET order for {ticker}.")
        
        if self.broker == "FLATTRADE":
            current_price = await self.get_live_price(ticker)
            if current_price <= 0:
                info = self.angel_info.get(ticker)
                current_price = float((info or {}).get('last_price', 0.0))
            
            # Marketable Limit Order (LMT required by Flattrade for API orders)
            raw_limit_price = current_price * 1.002 if (side in ["BUY", "LONG"]) else current_price * 0.998
            # Strict 0.10 NSE Tick Size Rounding (satisfies both 0.05 and 0.10 tick size rules)
            limit_price = round(round(raw_limit_price / 0.10) * 0.10, 2)
            
            market_params = {
                "buy_or_sell": "B" if side in ["BUY", "LONG"] else "S",
                "product_type": product_type, # "C" for CNC (Delivery), "I" for MIS (Intraday)
                "exchange": "NSE",
                "tradingsymbol": f"{ticker}-EQ",
                "quantity": str(qty),
                "discloseqty": 0,
                "price_type": "LMT",
                "price": limit_price,
                "retention": "DAY",
                "remarks": "ML_SWING" if product_type == "C" else "ML_INTRADAY"
            }
            resp = await self._retry_wrapper(self.client.place_order, **market_params)
            if isinstance(resp, dict) and resp.get("stat") == "Ok" and "norenordno" in resp:
                ord_no = str(resp["norenordno"])
                await asyncio.sleep(0.5) # Wait 500ms for exchange ORA check
                try:
                    book = await self._retry_wrapper(self.client.get_order_book)
                    if isinstance(book, list):
                        for o in book:
                            if str(o.get("norenordno")) == ord_no:
                                if o.get("status") == "REJECTED":
                                    rej_reason = o.get("rejreason", "Unknown ORA rejection")
                                    logger.error(f"Flattrade Exchange Order REJECTED for {ticker}: {rej_reason}")
                                    raise Exception(f"Flattrade Exchange REJECTED: {rej_reason}")
                except Exception as ex:
                    if "Flattrade Exchange REJECTED" in str(ex):
                        raise ex
                    logger.warning(f"Could not verify order book status for {ord_no}: {ex}")
                return ord_no
            raise Exception(f"Flattrade Order Rejected: {resp}")
        else:
            market_params = {
                "exchange_segment": "nse_cm",
                "trading_symbol": get_kotak_trading_symbol(ticker),
                "transaction_type": "B" if side == "BUY" or side == "LONG" else "S",
                "order_type": "MKT",
                "product": "CNC" if product_type == "C" else "MIS",
                "quantity": str(qty),
                "validity": "DAY",
                "price": "0"
            }
            resp = await self._retry_wrapper(self.client.place_order, **market_params)
            if isinstance(resp, dict):
                if resp.get("stat") != "Ok" or "nOrdNo" not in resp:
                    raise Exception(f"Kotak Order Rejected (No nOrdNo or stat != Ok): {resp}")
                return str(resp["nOrdNo"])
            elif isinstance(resp, str) and not resp.isdigit():
                # Sometimes SDK returns string if it's an error msg
                raise Exception(f"Kotak Order Failed string response: {resp}")
            return str(resp) if resp else "UNKNOWN_ORDER_ID"
    async def place_entry_order(self, ticker: str, current_price: float, side: str = "LONG", confidence: float = 0.0):
        try:
            if ticker in self.positions: return None
            # Kotak Neo does not need angel_info checks
            if current_price <= 0: current_price = await self.get_live_price(ticker)
            if current_price <= 0: return None
                    
            account = await self.get_account_info()
            available_cash = account["buying_power"]
            portfolio_value = account["portfolio_value"]
            
            params = self.get_adaptive_params(portfolio_value)
            leverage = params["leverage"]
            max_alloc = params["max_alloc"]
            
            # --- PRODUCT TYPE DETERMINATION ---
            # LONG = Cash Equity Delivery (CNC Swing)
            # SHORT = Intraday Margin (MIS, auto-squared-off at 3:10 PM)
            is_intraday = (side == "SHORT")
            product_type = "I" if is_intraday else "C"
            
            # Use ATR and historical range from signal metadata
            signal = await self.db.get_latest_signal(ticker)
            meta = signal.get("meta") if (signal and signal.get("meta")) else None

            if is_intraday:
                # --- DYNAMIC VOLATILITY-ADJUSTED INTRADAY MIS PROFILE ---
                # Stock-specific: No one-size-fits-all percentages.
                # Evaluates stock's ATR(14), day's high-low range, and historical volatility.
                atr = float(meta.get("ATR_14", current_price * 0.015)) if meta else (current_price * 0.015)
                atr_pct = (atr / current_price) if current_price > 0 else 0.015

                day_high = float(meta.get("High", current_price)) if meta else current_price
                day_low = float(meta.get("Low", current_price)) if meta else current_price
                day_range_pct = ((day_high - day_low) / current_price) if current_price > 0 else atr_pct

                # Composite intraday volatility factor (blends 14-period ATR with today's price action)
                eff_vol_pct = max(0.0080, (atr_pct * 0.65) + (day_range_pct * 0.35))

                # Dynamic Take-Profit Target (Achievable intraday with > 2:1 Reward-to-Risk):
                # Low-volatility large caps (~0.8-1% vol) -> ~1.40% TP
                # High-momentum mid caps (~3% vol) -> ~3.50% - 4.00% TP
                dynamic_tp_pct = max(0.0140, min(0.0400, eff_vol_pct * 1.35))
                tp_val = current_price * dynamic_tp_pct

                # Dynamic Stop Loss (Calibrated to natural volatility noise):
                dynamic_sl_pct = max(0.0060, min(0.0160, eff_vol_pct * 0.55))
                sl_val = current_price * dynamic_sl_pct

                # Dynamic trailing step size once in profit
                atr_trail_pct = max(0.0030, min(0.0080, eff_vol_pct * 0.25))

                # Expense lock trigger: Avoid premature 1m noise stop-outs while locking risk-free at +0.40% to +0.55%
                expense_lock_pct = max(0.0040, min(0.0055, eff_vol_pct * 0.25))

                logger.info(
                    f"🎯 DYNAMIC INTRADAY MIS PROFILE for {ticker} | Volatility: {eff_vol_pct*100:.2f}% | "
                    f"SL: ₹{sl_val:.2f} (-{dynamic_sl_pct*100:.2f}%) | "
                    f"TP: ₹{tp_val:.2f} (+{dynamic_tp_pct*100:.2f}%) | "
                    f"Expense Lock Trigger: +{expense_lock_pct*100:.2f}%"
                )
            else:
                # --- SWING DELIVERY (CNC) PROFILE ---
                # Multi-day hold: wider targets to overcome fixed DP charges
                if meta and "ATR_14" in meta:
                    atr = float(meta["ATR_14"])
                    dynamic_sl = atr * 1.5
                    sl_val = max(current_price * 0.0150, min(current_price * 0.0250, dynamic_sl))
                    dynamic_tp = atr * 3.5
                    tp_val = max(current_price * 0.0450, min(current_price * 0.0750, dynamic_tp))
                    atr_trail_pct = max(0.0100, min(0.0180, (atr * 1.0) / current_price))
                else:
                    sl_val = current_price * params["sl_pct"]
                    tp_val = current_price * params["tp_pct"]
                    atr_trail_pct = params["trail_callback_pct"]
                expense_lock_pct = params.get("trail_activation_pct", 0.0250)

                logger.info(f"🛡️ SWING CNC LONG for {ticker} | SL: ₹{sl_val:.2f} ({sl_val/current_price*100:.2f}%) | TP: ₹{tp_val:.2f} ({tp_val/current_price*100:.2f}%)")

            # --- POSITION SIZING (Safe 1x Cash Allocation) ---
            dollar_amount = available_cash * params["max_alloc"]
            qty = int(dollar_amount // current_price)
            if qty < 1: 
                logger.info(f"Capital Filter: Skipping {ticker} (Price ₹{current_price:.2f} exceeds available cash ₹{dollar_amount:.2f})")
                return None
            
            total_risk_inr = qty * sl_val
            logger.info(f"🎯 Position Sizing for {ticker} ({side}): {qty} shares @ ₹{current_price:.2f} | Max Risk: ₹{total_risk_inr:.2f} | Allocation: ₹{qty*current_price:,.2f}")

            if side == "LONG":
                sl_abs = round(current_price - sl_val, 2)
                tp_abs = round(current_price + tp_val, 2)
                trans_type = "BUY"
            else: # SHORT (Intraday MIS)
                sl_abs = round(current_price + sl_val, 2)
                tp_abs = round(current_price - tp_val, 2)
                trans_type = "SELL"

            if self.paper_mode:
                res = calculate_indian_equity_charges(qty, current_price, trans_type, is_intraday=is_intraday, broker=self.broker)
                trade_id = await self.db.save_trade(ticker, side, current_price, qty, "PAPER", sl_abs, tp_abs, entry_charges=res["total"])
                self.positions[ticker] = {
                    "id": trade_id, "qty": qty, "entry_price": current_price, "best_price": current_price,
                    "symbol": f"{ticker}-EQ", "token": "KOTAK", "sl": sl_abs, "tp": tp_abs, 
                    "type": side, "variety": "PAPER", "entry_time": get_now_ist(), "entry_charges": res["total"],
                    "leverage": leverage, "atr_trail_pct": atr_trail_pct, "is_intraday": is_intraday,
                    "expense_lock_pct": expense_lock_pct
                }
                signal = await self.db.get_latest_signal(ticker)
                alert_type = f"PAPER {side} ({'INTRADAY' if is_intraday else 'SWING'})"
                await telegram_bot.send_trade_alert(ticker, alert_type, current_price, confidence, "AI SIGNAL", meta=signal.get("meta") if signal else {})
                
                # 1x Cash Deduction
                margin_required = qty * current_price
                self.virtual_cash -= (margin_required + res["total"])
                    
                await self._save_paper_state()
                return trade_id

            # LIVE SMART EXECUTION
            order_id = await self._limit_chaser(ticker, trans_type, qty, product_type=product_type)
            if not order_id:
                raise Exception(f"Broker order submission failed for {ticker} (order_id is None)")
            fill_price = await self.get_live_price(ticker)
            if fill_price <= 0:
                fill_price = current_price
            
            if side == "LONG":
                sl_abs = round(fill_price - sl_val, 2)
                tp_abs = round(fill_price + tp_val, 2)
            else:
                sl_abs = round(fill_price + sl_val, 2)
                tp_abs = round(fill_price - tp_val, 2)

            res = calculate_indian_equity_charges(qty, fill_price, trans_type, is_intraday=is_intraday, broker=self.broker)
            trade_id = await self.db.save_trade(ticker, side, fill_price, qty, "LIVE", sl_abs, tp_abs, entry_charges=res["total"])
            
            # --- PLACE STOPLOSS_LIMIT ORDER ON THE EXCHANGE ---
            sl_order_id = None
            if side == "LONG":
                sl_transactiontype = "SELL"
                sl_trigger = round(round(sl_abs / 0.05) * 0.05, 2)
                sl_limit = round(round((sl_trigger * 0.998) / 0.05) * 0.05, 2)
            else:
                sl_transactiontype = "BUY"
                sl_trigger = round(round(sl_abs / 0.05) * 0.05, 2)
                sl_limit = round(round((sl_trigger * 1.002) / 0.05) * 0.05, 2)
                
            if self.broker == "FLATTRADE":
                sl_params = {
                    "buy_or_sell": sl_transactiontype,
                    "product_type": product_type,
                    "exchange": "NSE",
                    "tradingsymbol": f"{ticker}-EQ",
                    "quantity": qty,
                    "discloseqty": 0,
                    "price_type": "SL-M",
                    "price": 0,
                    "trigger_price": str(sl_trigger),
                    "retention": "DAY",
                    "remarks": "ML_SWING_SL" if not is_intraday else "ML_MIS_SL"
                }
            else:
                sl_params = {
                    "exchange_segment": "nse_cm",
                    "trading_symbol": get_kotak_trading_symbol(ticker),
                    "transaction_type": sl_transactiontype,
                    "order_type": "SL-M",
                    "product": "CNC" if not is_intraday else "MIS",
                    "quantity": str(qty),
                    "validity": "DAY",
                    "price": "0",
                    "trigger_price": str(sl_trigger)
                }
            
            try:
                sl_order_id = await self._retry_wrapper(self.client.place_order, **sl_params)
                if isinstance(sl_order_id, dict) and sl_order_id.get("stat") == "Not_Ok":
                    logger.error(f"Failed to place SL-M order for {ticker}: {sl_order_id.get('errMsg', sl_order_id)}")
                if sl_order_id:
                    actual_id = sl_order_id.get("nOrdNo") or sl_order_id.get("norenordno") if isinstance(sl_order_id, dict) else sl_order_id
                    logger.info(f"Exchange stop-loss order placed successfully. ID: {actual_id}")
                    await self.db.update_sl_order_id(trade_id, actual_id)
                    sl_order_id = actual_id
            except Exception as e:
                logger.error(f"Failed to place exchange-side stop loss order for {ticker}: {e}")
                await telegram_bot.send_error_alert("STOPLOSS PLACE FAILED", f"Failed to place stop loss order for {ticker}: {e}")

            self.positions[ticker] = {
                "id": trade_id, "qty": qty, "entry_price": fill_price, "sl": sl_abs, "tp": tp_abs, 
                "type": side, "order_id": order_id, "variety": "SMART_LIMIT", "entry_charges": res["total"],
                "leverage": leverage, "sl_order_id": sl_order_id, "atr_trail_pct": atr_trail_pct,
                "is_intraday": is_intraday, "expense_lock_pct": expense_lock_pct
            }
            signal = await self.db.get_latest_signal(ticker)
            alert_label = f"LIVE {side} ({'INTRADAY' if is_intraday else 'SWING'})"
            await telegram_bot.send_trade_alert(ticker, alert_label, fill_price, confidence, "BOT MANAGED", meta=signal.get("meta") if signal else {})
            self._save_paper_state()
            return order_id
        except Exception as e:
            import traceback
            logger.error(f"Entry order failed for {ticker}: {e}\n{traceback.format_exc()}")
            await telegram_bot.send_error_alert("ORDER FAILED", f"Failed to enter {ticker}: {e}")
            return None

    async def place_exit_order(self, ticker: str, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            pos = self.positions.get(ticker)
            if not pos: return False
            info = self.angel_info.get(ticker)
            if not info: return False
                
            qty = pos["qty"]
            entry_price = pos["entry_price"]
            side = pos.get("type", "LONG")
            variety = pos.get("variety", "NORMAL")

            if self.paper_mode:
                current_price = await self.get_live_price(ticker)
                if current_price <= 0:
                    current_price = pos.get("ltp")
                    if not current_price or current_price <= 0:
                        logger.error(f"Cannot exit {ticker} paper position. No valid price available.")
                        return False
                    logger.warning(f"Using last known LTP fallback for {ticker} exit.")

                # PAPER Mode Accounting: 
                # 1. Release Margin
                pos_leverage = pos.get("leverage", 3)
                margin_blocked = (qty * entry_price) / pos_leverage
                self.virtual_cash += margin_blocked
                
                # 2. Add/Subtract Net PnL (Value Change - Charges)
                if side == "LONG":
                    # For Cash Balance: We only subtract Exit Charges here because Entry Charges were already subtracted at entry
                    res = calculate_indian_equity_charges(qty, current_price, "SELL", is_intraday=False, broker=self.broker)
                    net_pnl_for_cash = (qty * (current_price - entry_price)) - res["total"]
                    self.virtual_cash += net_pnl_for_cash
                    
                    # For Database Log: Net PnL Val = (Exit_Value - Exit_Charges) - (Entry_Value + Entry_Charges)
                    net_pnl_val = (qty * current_price - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
                    pnl = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                else:
                    # For Cash Balance: Net PnL = (Entry_Value - Exit_Value) - Exit_Charges
                    res = calculate_indian_equity_charges(qty, current_price, "BUY", is_intraday=False, broker=self.broker)
                    net_pnl_for_cash = (qty * (entry_price - current_price)) - res["total"]
                    self.virtual_cash += net_pnl_for_cash
                    
                    # For Database Log: Net PnL Val = (Entry_Value - Entry_Charges) - (Exit_Value + Exit_Charges)
                    net_pnl_val = (qty * entry_price - pos.get("entry_charges", 0)) - (qty * current_price + res["total"])
                    pnl = (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
                
                await self.db.close_trade(pos["id"], current_price, pnl, exit_charges=res["total"], net_pnl_val=net_pnl_val)
                del self.positions[ticker]
                self.last_exit_times[ticker] = get_now_ist()
                await self.db.set_state("last_exit_times", {k: v.strftime("%Y-%m-%d %H:%M:%S") for k, v in self.last_exit_times.items()})
                
                if "STOP LOSS" in reason.upper() or "SL" in reason.upper():
                    self.daily_stopped_tickers.add(ticker)
                    await self.db.set_state("daily_stopped_tickers", list(self.daily_stopped_tickers))
                    await self.db.set_state("daily_stopped_date", str(get_now_ist().date()))
                    logger.warning(f"🚫 DAILY STOP-LOSS BLACKLIST: {ticker} exited ({reason}). Blacklisted for the rest of today.")
                
                console.print(f"[bold green]✔ PAPER CLOSED ({reason}): {ticker} @ ₹{current_price:,.2f} | Net PnL: ₹{net_pnl_val:+.2f} ({pnl*100:+.2f}%)[/bold green]")
                await telegram_bot.send_trade_alert(ticker, f"PAPER EXIT ({reason})", current_price, pnl)
                self._save_paper_state()
                return True

            # Check price before placing live exit order to abort if price is 0.0
            current_price = await self.get_live_price(ticker)
            if current_price <= 0:
                current_price = pos.get("ltp")
            if not current_price or current_price <= 0:
                logger.error(f"Cannot exit {ticker} live position. Aborting exit order - no valid price available.")
                return False

            # --- CANCEL STOP-LOSS ORDER ON EXCHANGE BEFORE EXIT ---
            sl_order_id = pos.get("sl_order_id")
            if sl_order_id:
                try:
                    logger.info(f"Cancelling exchange-side stop-loss order {sl_order_id} for {ticker}")
                    if self.broker == "FLATTRADE":
                        await self._retry_wrapper(self.client.cancel_order, orderno=str(sl_order_id))
                    else:
                        await self._retry_wrapper(self.client.cancel_order, order_id=str(sl_order_id), amo="NO")
                except Exception as e:
                    logger.warning(f"Failed to cancel stop loss order {sl_order_id} for {ticker}: {e}")

            # SMART EXIT (Limit Chaser)
            is_intraday = (side == "SHORT")
            product_type = "I" if is_intraday else "C"
            trans_type = "SELL" if side == "LONG" else "BUY"
            order_id = await self._limit_chaser(ticker, trans_type, qty, product_type=product_type)
            ltp = await self.get_live_price(ticker)
            
            if ltp <= 0:
                ltp = current_price
            
            if side == "LONG":
                pnl = (ltp - entry_price) / entry_price
                res = calculate_indian_equity_charges(qty, ltp, "SELL", is_intraday=False, broker=self.broker)
                net_pnl_val = (qty * ltp - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
            else:
                pnl = (entry_price - ltp) / entry_price
                res = calculate_indian_equity_charges(qty, ltp, "BUY", is_intraday=True, broker=self.broker)
                net_pnl_val = (qty * entry_price - pos.get("entry_charges", 0)) - (qty * ltp + res["total"])
                
            await self.db.close_trade(pos["id"], ltp, pnl, exit_charges=res["total"], net_pnl_val=net_pnl_val)
            del self.positions[ticker]
            self.last_exit_times[ticker] = get_now_ist()
            await self.db.set_state("last_exit_times", {k: v.strftime("%Y-%m-%d %H:%M:%S") for k, v in self.last_exit_times.items()})
            
            if "STOP LOSS" in reason.upper() or "SL" in reason.upper():
                self.daily_stopped_tickers.add(ticker)
                await self.db.set_state("daily_stopped_tickers", list(self.daily_stopped_tickers))
                await self.db.set_state("daily_stopped_date", str(get_now_ist().date()))
                logger.warning(f"🚫 DAILY STOP-LOSS BLACKLIST: {ticker} exited ({reason}). Blacklisted for the rest of today.")

            await telegram_bot.send_trade_alert(ticker, f"LIVE EXIT ({reason})", ltp, pnl)
            self._save_paper_state()
            return True
        except Exception as e:
            logger.error(f"Sell order failed: {e}")
            if is_market_open():
                await telegram_bot.send_error_alert("ORDER FAILED", f"Failed to sell {ticker}: {e}")
            return False

    async def _update_model_weights(self):
        """Fetches latest model performance weights from the database."""
        try:
            self.model_weights = await self.db.get_model_accuracy_weights(lookback_signals=100)
            logger.info(f"Refreshed Adaptive Ensemble Weights: {self.model_weights}")
        except Exception as e:
            logger.error(f"Failed to fetch model weights: {e}")
            self.model_weights = {}

    async def get_signal(self, ticker: str) -> dict:
        async with self.semaphore:
            try:
                period = "59d" # Max allowed by yfinance for 15m intervals to satisfy rolling windows
                df_raw = await asyncio.to_thread(fetch_stock_data, ticker, period=period, interval=self.interval)
                if df_raw.empty: return {}
                sentiment = await asyncio.to_thread(fetch_news_sentiment, ticker)
                tf = "hourly" if self.interval in ["1h", "60m"] else ("daily" if self.interval in ["1d", "daily"] else "15m")
                df_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe=tf, is_live=True)
                if df_features.empty: return {}
                
                if not self.models_loaded_status.get(ticker, False):
                    async with self.model_lock:
                        if not self.models_loaded_status.get(ticker, False):
                            # Train on the EXACT SAME interval data to prevent ML Distribution Shift.
                            # We use is_live=False so the last `horizon` rows are dropped and the Target is mathematically pure.
                            df_train_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe=tf, is_live=False)
                            if len(df_train_features) > 100:
                                await asyncio.to_thread(self.predictors[ticker].train_models, df_train_features)
                                t_dir = os.path.join(self.models_dir, ticker)
                                await asyncio.to_thread(self.predictors[ticker].save_models, t_dir)
                                self.models_loaded_status[ticker] = True
                                logger.info(f"✔ Models trained on {len(df_train_features)} {tf} rows for {ticker}")
                    
                last_row = df_features.tail(1).copy()
                res = await asyncio.to_thread(self.predictors[ticker].infer_live, last_row, weights=self.model_weights)
                if res:
                    res["last_price"] = float(last_row['Close'].iloc[-1])
                    for col in ['RSI_14', 'MACD', 'Sentiment_Proxy', 'ATR_14', 'ADX_14', 'CHOP_14', 'Relative_Strength_vs_Index']:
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
        table.add_column("Ticker", style="cyan"); table.add_column("Type", style="white")
        table.add_column("Pos", style="white"); table.add_column("Hold", style="white")
        table.add_column("Price", style="white"); table.add_column("Signal", style="white")
        table.add_column("Conf", style="white"); table.add_column("PnL%", style="white")
        
        for ticker in self.tickers:
            pos = self.positions.get(ticker)
            ltp = all_signals.get(ticker, {}).get("last_price", 0.0) 
            ens = all_signals.get(ticker, {}).get("Ensemble Voter", {})
            
            # PnL Safety: Fallback to entry price if LTP fetch failed temporarily
            display_ltp = ltp if ltp > 0 else (pos["entry_price"] if pos else 0.0)
            type_str = pos.get("type", "LONG") if pos else "-"
            qty_str = str(pos.get("qty", 0)) if pos else "0"
            
            hold_str = "-"
            if pos and pos.get("entry_time"):
                entry_time = pos["entry_time"]
                # Force IST for duration calculation to be server-agnostic
                if hasattr(entry_time, 'tzinfo') and entry_time.tzinfo is None:
                    entry_time = pytz.UTC.localize(entry_time).astimezone(ET_TZ)
                elif not hasattr(entry_time, 'tzinfo'):
                     # Handle cases where it might be a string (unlikely but safe)
                     try: entry_time = pd.to_datetime(entry_time).tz_localize('UTC').tz_convert('Asia/Kolkata')
                     except: pass
                
                diff = get_now_ist() - entry_time
                minutes = int(diff.total_seconds() // 60)
                hold_str = f"{minutes}m" if minutes < 60 else f"{minutes//60}h {minutes%60}m"

            pnl_str = "-"
            if pos:
                side = pos.get("type", "LONG")
                if side == "LONG":
                    pnl = ((display_ltp - pos["entry_price"]) / pos["entry_price"]) * 100
                else:
                    pnl = ((pos["entry_price"] - display_ltp) / pos["entry_price"]) * 100
                pnl_str = f"[{'green' if pnl>=0 else 'red'}]{pnl:+.2f}%[/{'green' if pnl>=0 else 'red'}]"
            
            # Row Styling: Highlight if signal is opposite to position
            v_str = "[bold green]BUY 🔼[/bold green]" if ens.get("prediction") == 1 else "[bold red]SELL 🔽[/bold red]" if ens.get("prediction") == 0 else "-"
            row_style = None
            if pos and ens.get("prediction") is not None:
                if (pos.get("type") == "LONG" and ens.get("prediction") == 0) or \
                   (pos.get("type") == "SHORT" and ens.get("prediction") == 1):
                    row_style = "on yellow" # Warning: Signal Reversal
            
            table.add_row(ticker, type_str, qty_str, hold_str, f"₹{ltp:,.2f}", v_str, f"{ens.get('confidence',0)*100:.1f}%", pnl_str, style=row_style)
        console.print(table)
        if self.shadow_positions:
            st = Table(title="👻 Shadow Portfolio Status")
            st.add_column("Ticker"); st.add_column("Type"); st.add_column("LTP"); st.add_column("PnL%")
            for t, p in self.shadow_positions.items():
                ltp = all_signals.get(t, {}).get("last_price", 0.0)
                pnl = ((ltp - p["entry_price"]) / p["entry_price"] if p.get("type")=="LONG" else (p["entry_price"]-ltp)/p["entry_price"]) * 100
                st.add_row(t, p.get("type"), f"₹{ltp:,.2f}", f"[{'green' if pnl>=0 else 'red'}]{pnl:+.2f}%")
            console.print(st)
        console.print(f"Actual Cash: ₹{account.get('cash', 0):,.2f} | Buying Power (3x): ₹{account.get('buying_power', 0):,.2f} | Portfolio Equity: ₹{account.get('portfolio_value', 0):,.2f}\n")

    async def _trigger_daily_report(self, account_info: dict):
        try:
            p_type = "PAPER" if self.paper_mode else "LIVE"
            stats = await self.db.get_daily_stats(p_type)
            final_net_worth = account_info.get('portfolio_value', 100000.0)
            opening_bal = await self.db.get_opening_balance(p_type) or final_net_worth
            daily_return_val = final_net_worth - opening_bal
            stats.update({'net_worth': final_net_worth, 'total_pnl_val': stats.get('total_pnl_val', 0.0), 'unrealized_pnl': daily_return_val - stats.get('total_pnl_val', 0.0), 'total_pnl_perc': (daily_return_val/opening_bal*100) if opening_bal>0 else 0.0})
            
            shadow_stats = await self.db.get_daily_stats("SHADOW")
            # Log account status clearly separated between LIVE and SHADOW
            equity = await self._calculate_shadow_equity()
            buying_power = self.shadow_cash * 3
            logger.info(f"LIVE STATUS: Cash: ₹{account_info.get('cash', 0):.2f} | Equity: ₹{final_net_worth:.2f}")
            logger.info(f"SHADOW STATUS: Cash: {self.shadow_cash:.2f} | Buying Power (3x): {buying_power:.2f} | Total Equity: {equity:.2f}")
            
            shadow_opening = await self.db.get_opening_balance("SHADOW") or equity
            s_return = equity - shadow_opening
            shadow_stats.update({'net_worth': equity, 'total_pnl_val': shadow_stats.get('total_pnl_val', 0.0), 'unrealized_pnl': s_return - shadow_stats.get('total_pnl_val', 0.0), 'total_pnl_perc': (s_return/shadow_opening*100) if shadow_opening>0 else 0.0})
            
            await telegram_bot.send_daily_report(stats, shadow_stats)
        except Exception as e: logger.error(f"Report failed: {e}")

    async def _evaluate_ticker(self, ticker: str) -> dict:
        await asyncio.sleep(random.uniform(1, 5)) # Increased delay to prevent Angel One rate limiting
        sig = await self.get_signal(ticker)
        if sig:
            ens = sig.get("Ensemble Voter", {})
            conf = ens.get("confidence", 0)
            p = await self.get_live_price(ticker)
            
            now = get_now_ist()
            # SHADOW ENTRY THRESHOLD: 0.80
            # Also enforce a 60-minute per-ticker cooldown after any exit (LONG or SHORT)
            # to prevent whipsaw re-entries on the same ticker.
            if p > 0 and conf >= 0.80 and is_market_open() and (now.hour < 13 or (now.hour == 13 and now.minute <= 30)):
                
                # Check daily trade cap (Max 12 trades per day for Shadow)
                if ticker not in self.shadow_positions:
                    shadow_trades_today = await self.db.pool.fetchval(
                        "SELECT COUNT(*) FROM trades WHERE portfolio_type = 'SHADOW' AND CAST(entry_time AS DATE) = $1", 
                        now.date()
                    )
                    if shadow_trades_today >= 12:
                        logger.info(f"🛑 SHADOW DAILY CAP REACHED: Already taken {shadow_trades_today} trades today. Skipping {ticker}.")
                        return sig
                
                shadow_last_exit = self.last_exit_times.get(ticker)
                shadow_in_cooldown = shadow_last_exit and (now - shadow_last_exit).total_seconds() < 3600
                if ticker in self.daily_stopped_tickers:
                    logger.info(f"🚫 SHADOW SL BLACKLIST: {ticker} blocked after stopping out earlier today.")
                elif self.shadow_circuit_broken_date != now.date() and not shadow_in_cooldown:
                    if ens.get("prediction") == 1: await self._execute_shadow_buy(ticker, p, conf, meta=sig.get("meta"))
                    elif ens.get("prediction") == 0: await self._execute_shadow_short(ticker, p, conf, meta=sig.get("meta"))
                elif shadow_in_cooldown:
                    mins_left = int((3600 - (now - shadow_last_exit).total_seconds()) / 60)
                    logger.info(f"🕐 SHADOW COOLDOWN: {ticker} blocked for {mins_left} more min(s) after recent exit.")
            
            await asyncio.sleep(1.5)
            return sig
        return {}

    async def _sync_memory_with_db(self):
        try:
            portfolio_type = "PAPER" if self.paper_mode else "LIVE"
            paper_trades = await self.db.get_active_trades(portfolio_type)
            
            db_symbols = {t['symbol']: t for t in paper_trades}
            
            for sym, t in db_symbols.items():
                if sym not in self.positions:
                    logger.warning(f"🔄 MEMORY SYNC: Injecting missing OPEN trade for {sym} from DB.")
                self.positions[sym] = self._build_position_dict(t, existing=self.positions.get(sym))
            
            for sym in list(self.positions.keys()):
                if sym not in db_symbols:
                    logger.warning(f"🔄 MEMORY SYNC: Removing {sym} from memory (marked CLOSED in DB).")
                    del self.positions[sym]

            shadow_trades = await self.db.get_active_trades("SHADOW")
            shadow_symbols = {t['symbol']: t for t in shadow_trades}
            
            for sym, t in shadow_symbols.items():
                if sym not in self.shadow_positions:
                    logger.warning(f"🔄 MEMORY SYNC (SHADOW): Injecting missing OPEN trade for {sym} from DB.")
                self.shadow_positions[sym] = {
                    "id": t['id'],
                    "qty": int(t['qty']),
                    "entry_price": float(t['entry_price']),
                    "type": t['type'],
                    "entry_time": t['entry_time'],
                    "entry_charges": float(t['entry_charges']) if t.get('entry_charges') else 0.0,
                    "best_price": float(t['best_price']) if t.get('best_price') else float(t['entry_price']),
                    "leverage": int(t['leverage']) if t.get('leverage') else 3
                }
                
            for sym in list(self.shadow_positions.keys()):
                if sym not in shadow_symbols:
                    logger.warning(f"🔄 MEMORY SYNC (SHADOW): Removing {sym} from memory (marked CLOSED in DB).")
                    del self.shadow_positions[sym]
                    
        except Exception as e:
            logger.error(f"Failed to sync memory with DB: {e}")

    async def _reconcile_exchange_positions(self):
        if self.paper_mode: return
        try:
            logger.info(f"🔍 Running Startup {self.broker} Position Reconciliation...")
            live_holdings = {}
            if self.broker == "FLATTRADE":
                res = await self._retry_wrapper(self.client.get_positions)
                if res and isinstance(res, list):
                    for p in res:
                        sym = p.get('tsym', '').replace('-EQ', '')
                        net_qty = int(p.get('netqty', 0))
                        if net_qty != 0:
                            live_holdings[sym] = abs(net_qty)
                # Multi-day Swing Trades (CNC / Delivery) roll into holdings / BTST on Day 2+
                holdings_res = await self._retry_wrapper(self.client.get_holdings)
                if holdings_res and isinstance(holdings_res, list):
                    for h in holdings_res:
                        total_holding = int(h.get('holdqty', 0)) + int(h.get('btstqty', 0))
                        if total_holding <= 0:
                            continue
                        sym = None
                        for exch_item in h.get('exch_tsym', []):
                            raw_sym = exch_item.get('tsym', '').replace('-EQ', '')
                            if exch_item.get('exch') == 'NSE':
                                sym = raw_sym
                                break
                            elif not sym:
                                sym = raw_sym
                        if sym:
                            live_holdings[sym] = total_holding
            else:
                res = await self._retry_wrapper(self.client.positions)
                if res and res.get('status') and res.get('data'):
                    for p in res['data']:
                        sym = p.get('tradingsymbol', '').replace('-EQ', '')
                        net_qty = int(p.get('netqty', 0))
                        if net_qty != 0:
                            live_holdings[sym] = abs(net_qty)
            
            discrepancies = []
            auto_healed = []
            for sym in list(self.positions.keys()):
                pos = self.positions[sym]
                db_qty = pos['qty']
                live_qty = live_holdings.get(sym, 0)
                if db_qty != live_qty:
                    if live_qty == 0:
                        # AUTO-HEAL: Broker squared off the position (e.g. SL hit or EOD). Sync the bot!
                        logger.warning(f"🔧 AUTO-HEALING: {sym} has 0 qty on broker. Closing ghost position in DB.")
                        current_price = pos.get('ltp') or pos['entry_price']
                        pnl_pct = (current_price - pos['entry_price']) / pos['entry_price'] if pos.get('type') == 'LONG' else (pos['entry_price'] - current_price) / pos['entry_price']
                        await self.db.close_trade(pos["id"], current_price, pnl_pct)
                        del self.positions[sym]
                        auto_healed.append(sym)
                    else:
                        discrepancies.append(f"• <b>{sym}</b>: DB expects {db_qty}, Broker has {live_qty}")
            
            if discrepancies:
                msg = "⚠️ <b>CRITICAL POSITION MISMATCH</b> ⚠️\nBot database is out of sync with Broker live positions:\n" + "\n".join(discrepancies)
                logger.error(msg)
                if 'telegram_bot' in globals():
                    await telegram_bot.send_message(msg)
            elif not discrepancies and not auto_healed:
                logger.info("✅ Broker positions match Database perfectly.")
        except Exception as e:
            logger.error(f"Failed to reconcile exchange positions: {e}")

    async def _eod_monitor(self):
        """
        Runs in parallel.
        - Multi-day Swing Trades (LONG / CNC Delivery) are held across sessions (no auto-exit).
        - Intraday Trades (SHORT / MIS) MUST be squared off before 3:15 PM to comply with SEBI rules.
        """
        while self.running:
            try:
                now = get_now_ist()
                # Square off all Intraday MIS positions at 2:45 PM IST to beat Flattrade's 3:15 PM RMS cutoff
                # This guarantees we NEVER get hit with the ₹59 broker auto square-off call & trade penalty
                if is_market_open() and ((now.hour == 14 and now.minute >= 45) or now.hour >= 15):
                    for ticker, pos in list(self.positions.items()):
                        if pos.get("type") == "SHORT" or pos.get("is_intraday"):
                            logger.info(f"⏰ PRE-RMS AUTO SQUARE-OFF (2:45 PM) for intraday {ticker} at {now.strftime('%H:%M:%S')}")
                            await self.place_exit_order(ticker, reason="INTRADAY 2:45PM CLOSE")
            except Exception as e:
                logger.error(f"Error in EOD monitor: {e}")
            await asyncio.sleep(30)


    async def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Portfolio Scanner for {', '.join(self.tickers)}...[/bold blue]")
        first_run = True
        
        # Start the parallel EOD Monitor task
        if not run_once:
            asyncio.create_task(self._eod_monitor())
            
        while self.running:
            try:
                if not self.db.pool: await self.db.connect(); await self._load_states_from_db()
                
                if first_run:
                    await self._update_model_weights()
                    first_run = False
                if not await self.check_system_health(): await self._interruptible_sleep(60); continue
                
                account = await self.get_account_info()
                await self._sync_memory_with_db()
                current_prices = await self.get_bulk_prices()
                
                now = get_now_ist()
                p_type = "PAPER" if self.paper_mode else "LIVE"
                
                # Fetch total trades taken today to enforce strict daily limit
                daily_stats = await self.db.get_daily_stats(p_type)
                self.daily_trades_count = daily_stats.get("trades_count", 0)
                
                # Check persistent state on fresh start
                if self.opening_balance is None:
                    # Initialize state from DB
                    await self._load_states_from_db()
                    
                    # Start WebSocket Sidecar now that angel_info has DB tokens
                    self._start_websocket_sidecar()
                    
                    await self._reconcile_exchange_positions()
                    
                    self.opening_balance = await self.db.get_state(f"opening_balance_{p_type}")
                    self.shadow_opening_balance = await self.db.get_state("opening_balance_SHADOW")
                    
                    paper_cb_str = await self.db.get_state("paper_circuit_broken_date")
                    if paper_cb_str: self.paper_circuit_broken_date = datetime.strptime(paper_cb_str, "%Y-%m-%d").date()
                    shadow_cb_str = await self.db.get_state("shadow_circuit_broken_date")
                    if shadow_cb_str: self.shadow_circuit_broken_date = datetime.strptime(shadow_cb_str, "%Y-%m-%d").date()
                    hb_date_str = await self.db.get_state("last_heartbeat_date")
                    if hb_date_str: self.last_heartbeat_date = datetime.strptime(hb_date_str, "%Y-%m-%d").date()
                    reset_date_str = await self.db.get_state("last_reset_date")
                    if reset_date_str: self.last_reset_date = datetime.strptime(reset_date_str, "%Y-%m-%d").date()
                    preflight_str = await self.db.get_state("last_preflight_date")
                    if preflight_str: self.last_preflight_date = datetime.strptime(preflight_str, "%Y-%m-%d").date()
                    reconcile_str = await self.db.get_state("last_reconcile_date")
                    if reconcile_str: self.last_reconcile_date = datetime.strptime(reconcile_str, "%Y-%m-%d").date()
                    
                    exit_times_raw = await self.db.get_state("last_exit_times", {})
                    self.last_exit_times = {k: IST.localize(datetime.strptime(v, "%Y-%m-%d %H:%M:%S")) for k, v in exit_times_raw.items()}
                    
                    stopped_raw = await self.db.get_state("daily_stopped_tickers", [])
                    stopped_date = await self.db.get_state("daily_stopped_date", "")
                    if stopped_date == str(now.date()) and isinstance(stopped_raw, list):
                        self.daily_stopped_tickers = set(stopped_raw)
                        logger.info(f"Restored daily stopped tickers blacklist: {self.daily_stopped_tickers}")
                    else:
                        self.daily_stopped_tickers = set()

                    profit_lock_raw = await self.db.get_state("daily_profit_locked", False)
                    profit_lock_date = await self.db.get_state("daily_profit_locked_date", "")
                    if profit_lock_date == str(now.date()) and profit_lock_raw:
                        # RE-VALIDATE: Don't blindly trust the DB flag. Recalculate actual profit.
                        current_equity = account.get('portfolio_value', 0)
                        real_profit = current_equity - self.opening_balance if self.opening_balance else 0.0
                        if real_profit >= 1000.0:
                            self.daily_profit_locked = True
                            self.daily_profit_locked_date = now.date()
                            logger.info(f"Restored daily profit target lock: ACTIVE (verified real profit +₹{real_profit:,.2f}).")
                        else:
                            self.daily_profit_locked = False
                            self.daily_profit_locked_date = None
                            await self.db.set_state("daily_profit_locked", False)
                            await self.db.set_state("daily_profit_locked_date", "")
                            logger.warning(f"⚠️ Stale profit lock detected! DB said locked but real profit is only +₹{real_profit:,.2f}. Lock CLEARED.")
                    else:
                        self.daily_profit_locked = False
                        self.daily_profit_locked_date = None

                # Daily Reset (Only once per day)
                if (not self.last_reset_date or self.last_reset_date != now.date()):
                    logger.info("New day detected. Resetting daily state...")
                    
                    # Force proactive re-authentication for the new trading day
                    if not self.paper_mode:
                        logger.info(f"Forcing {self.broker} re-authentication for the new trading day...")
                        new_client = self._get_broker_client(force_new=True)
                        if new_client:
                            self.client = new_client
                            logger.info("Daily re-authentication successful. Restarting WebSocket Sidecar...")
                            self._start_websocket_sidecar()
                    
                    # 1. Reset Primary Opening Balance
                    if not self.paper_mode and account.get('portfolio_value', 0) > 0:
                        self.opening_balance = float(account.get('portfolio_value'))
                    else:
                        self.opening_balance = await self.db.get_opening_balance(p_type)
                        if not self.opening_balance: self.opening_balance = account.get('portfolio_value', 100000.0)
                    await self.db.set_state(f"opening_balance_{p_type}", self.opening_balance)
                    
                    # 2. Reset Shadow Opening Balance
                    self.shadow_opening_balance = await self.db.get_opening_balance("SHADOW")
                    if not self.shadow_opening_balance: self.shadow_opening_balance = await self._calculate_shadow_equity()
                    await self.db.set_state("opening_balance_SHADOW", self.shadow_opening_balance)
                    
                    # 3. Clear Circuit Breaker, Daily SL Blacklist & Daily Profit Lock
                    self.paper_circuit_broken_date = None
                    self.shadow_circuit_broken_date = None
                    await self.db.set_state("paper_circuit_broken_date", None)
                    await self.db.set_state("shadow_circuit_broken_date", None)
                    self.daily_stopped_tickers.clear()
                    await self.db.set_state("daily_stopped_tickers", [])
                    await self.db.set_state("daily_stopped_date", str(now.date()))
                    self.daily_profit_locked = False
                    self.daily_profit_locked_date = None
                    await self.db.set_state("daily_profit_locked", False)
                    await self.db.set_state("daily_profit_locked_date", "")
                    
                    self.last_reset_date = now.date()
                    await self.db.set_state("last_reset_date", self.last_reset_date.strftime("%Y-%m-%d"))
                
                # Safety fallbacks for opening balances
                if self.opening_balance is None:
                    self.opening_balance = account.get('portfolio_value', 100000.0)
                    await self.db.set_state(f"opening_balance_{p_type}", self.opening_balance)
                
                if self.shadow_opening_balance is None:
                    self.shadow_opening_balance = await self._calculate_shadow_equity()
                    await self.db.set_state("opening_balance_SHADOW", self.shadow_opening_balance)

                # RISK CIRCUIT BREAKER (Check both Primary and Shadow)
                max_loss_pct = float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", 0.016))
                MAX_DAILY_LOSS_INR = float(os.getenv("MAX_DAILY_LOSS_INR", 150.0))
                
                # Direct Database Realized PnL Query for 100% accuracy (immune to broker margin lag)
                daily_stats = await self.db.get_daily_stats(p_type)
                daily_realized_pnl = float(daily_stats.get("total_pnl_val", 0.0) or 0.0)
                
                # Calculate real-time open positions unrealized PnL
                open_unrealized_pnl = 0.0
                for pos_t, pos_data in self.positions.items():
                    ltp_val = current_prices.get(pos_t, 0.0) or pos_data.get('entry_price', 0.0)
                    if ltp_val > 0:
                        pos_q = pos_data.get('qty', 0)
                        pos_e = pos_data.get('entry_price', 0.0)
                        if pos_data.get('type') == 'LONG':
                            open_unrealized_pnl += (ltp_val - pos_e) * pos_q
                        else:
                            open_unrealized_pnl += (pos_e - ltp_val) * pos_q
                
                total_today_pnl = daily_realized_pnl + open_unrealized_pnl
                
                # 1. Primary Portfolio Drawdown (computed strictly from actual P&L, immune to CNC T+1 cash shifts)
                current_equity = account.get('portfolio_value', 0)
                if not self.paper_mode and (self.opening_balance is None or self.opening_balance < 2000.0) and current_equity > 5000.0:
                    logger.warning(f"🔧 Self-healing corrupted opening_balance ({self.opening_balance}) -> ₹{current_equity:.2f}")
                    self.opening_balance = float(current_equity)
                    await self.db.set_state(f"opening_balance_{p_type}", self.opening_balance)

                base_equity = max(self.opening_balance or 0.0, current_equity, 6000.0)
                primary_drawdown = max(0.0, -total_today_pnl / base_equity)
                
                # 2. Shadow Portfolio Drawdown
                shadow_equity = await self._calculate_shadow_equity()
                shadow_opening = self.shadow_opening_balance or 10000.0
                shadow_drawdown = (shadow_opening - shadow_equity) / shadow_opening if shadow_opening > 0 else 0
                
                # IMPORTANT: Only trigger circuit breaker if market is open and we haven't broken today yet
                if is_market_open():
                    paper_broken_today = (self.paper_circuit_broken_date == now.date())
                    shadow_broken_today = (self.shadow_circuit_broken_date == now.date())
                    
                    is_primary_breached = (primary_drawdown >= max_loss_pct) or (total_today_pnl <= -MAX_DAILY_LOSS_INR)
                    if is_primary_breached and not paper_broken_today:
                        loss_detail = f"-₹{abs(total_today_pnl):.2f}" if total_today_pnl < 0 else f"{primary_drawdown*100:.2f}%"
                        msg = (
                            f"🛑 <b>PRIMARY CIRCUIT BREAKER TRIGGERED</b>\n"
                            f"Daily Loss Hit: <b>{loss_detail}</b> (Cap: -₹{MAX_DAILY_LOSS_INR:.0f})\n"
                            f"Closing all open positions and halting LIVE trading for the rest of today."
                        )
                        logger.warning(msg)
                        await telegram_bot.send_message(msg)
                        if self.paper_mode or is_market_open():
                            for t in list(self.positions.keys()):
                                await self.place_exit_order(t, reason="CIRCUIT BREAKER")
                        self.paper_circuit_broken_date = now.date()
                        await self.db.set_state("paper_circuit_broken_date", self.paper_circuit_broken_date.strftime("%Y-%m-%d"))
                        account = await self.get_account_info()
                        
                    if shadow_drawdown >= max_loss_pct and not shadow_broken_today:
                        msg = f"🛑 <b>SHADOW CIRCUIT BREAKER TRIGGERED</b>\nMax Daily Drawdown: {shadow_drawdown*100:.2f}%\nClosing all SHADOW positions and halting SHADOW trades."
                        logger.warning(msg)
                        await telegram_bot.send_message(msg)
                        for t in list(self.shadow_positions.keys()):
                            await self._execute_shadow_sell(t, current_prices.get(t, 0.0), reason="CIRCUIT BREAKER")
                        self.shadow_circuit_broken_date = now.date()
                        await self.db.set_state("shadow_circuit_broken_date", self.shadow_circuit_broken_date.strftime("%Y-%m-%d"))
                
                if self.paper_circuit_broken_date == now.date() and self.shadow_circuit_broken_date == now.date():
                    self._print_status(all_signals if 'all_signals' in locals() else {}, account)
                    logger.info("Both circuit breakers active. Sleeping until tomorrow...")
                    await self._interruptible_sleep(3600)
                    continue


                # --- 🎯 DAILY PROFIT TARGET LOCK ("BANK THE WIN") ---
                # If portfolio gains >= ₹1000 net today, lock the win to prevent giving profits back
                DAILY_PROFIT_TARGET_INR = 1000.0
                primary_profit = current_equity - self.opening_balance if self.opening_balance else 0.0
                if primary_profit >= DAILY_PROFIT_TARGET_INR and not self.daily_profit_locked:
                    self.daily_profit_locked = True
                    self.daily_profit_locked_date = now.date()
                    await self.db.set_state("daily_profit_locked", True)
                    await self.db.set_state("daily_profit_locked_date", str(now.date()))
                    lock_msg = (
                        f"🎯 <b>DAILY PROFIT TARGET LOCKED!</b>\n"
                        f"Today's Net Profit: <b>+₹{primary_profit:,.2f}</b>\n"
                        f"Status: 🏆 <b>Win Secured for the Day!</b>\n"
                        f"New trade entries are now locked to preserve capital. Open positions will be trailed safely to target."
                    )
                    logger.info(f"🎯 Daily Profit Target reached (+₹{primary_profit:.2f}). Locking new entries for today.")
                    await telegram_bot.send_message(lock_msg)

                # --- 📱 9:00 AM PRE-MARKET HEALTH CHECK ---
                if now.hour == 9 and 0 <= now.minute < 15 and self.last_preflight_date != now.date():
                    try:
                        p_type = "PAPER" if self.paper_mode else "LIVE"
                        api_status = "🟢 Authenticated & Connected" if (self.client or self.paper_mode) else "🔴 Disconnected"
                        db_status = "🟢 Connected (TimescaleDB)" if self.db.pool else "🔴 Disconnected"
                        models_count = len(self.models)
                        
                        preflight_msg = (
                            f"🚀 <b>PRE-MARKET HEALTH CHECK (09:00 IST)</b>\n"
                            f"────────────────────────\n"
                            f"• <b>Mode:</b> {p_type}\n"
                            f"• <b>Broker API:</b> {api_status}\n"
                            f"• <b>Database:</b> {db_status}\n"
                            f"• <b>Active Models:</b> {models_count} loaded\n"
                            f"• <b>Risk Controls:</b>\n"
                            f"   - Daily Win Lock: +₹1000 Target\n"
                            f"   - Max Drawdown: 2.5% Circuit Breaker\n"
                            f"   - Sector Cap: Max 1 per Sector\n"
                            f"   - SL Blacklist: Active\n"
                            f"────────────────────────\n"
                            f"🎯 <b>System is primed and ready for 09:15 AM!</b>"
                        )
                        await telegram_bot.send_message(preflight_msg)
                        self.last_preflight_date = now.date()
                        await self.db.set_state("last_preflight_date", self.last_preflight_date.strftime("%Y-%m-%d"))
                    except Exception as e:
                        logger.error(f"Pre-flight health check error: {e}")

                # --- 🕒 3:30 PM POST-MARKET RECONCILIATION ---
                # Auto-heal any ghost positions that the broker auto-squared-off at EOD
                if now.hour == 15 and now.minute >= 30 and self.last_reconcile_date != now.date():
                    if not self.paper_mode and (self.positions or self.shadow_positions):
                        logger.info("🕒 POST-MARKET RECONCILIATION: Checking for broker-enforced square-offs...")
                        await self._reconcile_exchange_positions()
                    self.last_reconcile_date = now.date()
                    await self.db.set_state("last_reconcile_date", self.last_reconcile_date.strftime("%Y-%m-%d"))

                if is_market_open() and now.hour == 9 and now.minute >= 16 and self.last_heartbeat_date != now.date():
                    p_type = "PAPER" if self.paper_mode else "LIVE"
                    
                    # Refresh adaptive weights at market open
                    await self._update_model_weights()
                    
                    msg = f"✅ <b>SYSTEM ONLINE</b>\nScanning {len(self.tickers)} stocks.\nMode: {p_type}"
                    if self.model_weights:
                        msg += f"\nAdaptive Weights active for {len(self.model_weights)} models."
                    
                    await telegram_bot.send_message(msg)
                    self.last_heartbeat_date = now.date()
                    await self.db.set_state("last_heartbeat_date", self.last_heartbeat_date.strftime("%Y-%m-%d"))

                # Process tickers sequentially with a small delay to avoid broker rate limits
                results = []
                for t in self.tickers:
                    res = await self._evaluate_ticker(t)
                    results.append(res)
                    await asyncio.sleep(1.0) # 1-second throttle
                all_signals = {t: s for t, s in zip(self.tickers, results) if s}
                for t, s in all_signals.items():
                    p = current_prices.get(t, 0.0)
                    if p > 0: s["last_price"] = p

                # ---------------- DYNAMIC MARKET REGIME DETECTOR ----------------
                # Immune to yfinance 429 rate limits. Uses internal ensemble consensus across
                # market heavyweights (Reliance, HDFC, ICICI, Infosys, TCS, LT, SBIN) & market breadth.
                heavyweights = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "LT", "SBIN"]
                hw_votes = [
                    all_signals[h].get("Ensemble Voter", {}).get("prediction")
                    for h in heavyweights
                    if h in all_signals and "Ensemble Voter" in all_signals[h]
                ]
                hw_shorts = sum(1 for v in hw_votes if v == 0)
                hw_longs = sum(1 for v in hw_votes if v == 1)
                total_hw = len(hw_votes) if hw_votes else 1

                all_shorts = sum(1 for s in all_signals.values() if s.get("Ensemble Voter", {}).get("prediction") == 0)
                all_longs = sum(1 for s in all_signals.values() if s.get("Ensemble Voter", {}).get("prediction") == 1)
                total_signals_count = len(all_signals) if all_signals else 1

                if (hw_shorts / total_hw >= 0.55) or (all_shorts / total_signals_count >= 0.55):
                    new_regime = "BEARISH"
                elif (hw_longs / total_hw >= 0.55) or (all_longs / total_signals_count >= 0.55):
                    new_regime = "BULLISH"
                else:
                    new_regime = "NEUTRAL"

                if new_regime != self.market_regime:
                    logger.warning(f"🌐 MARKET REGIME SHIFT: {self.market_regime} -> {new_regime} (Heavyweights: {hw_shorts}S/{hw_longs}L, Breadth: {all_shorts}S/{all_longs}L)")
                    self.market_regime = new_regime
                # ----------------------------------------------------------------

                await self._update_managed_positions(prices=current_prices, signals=all_signals)
                await self._update_shadow_positions(prices=current_prices)
                self._print_status(all_signals, account)
                
                if (is_market_open() or run_once) and self.paper_circuit_broken_date != now.date():
                    # --- SNIPER MODE: Max 2 High-Conviction Positions ---
                    # Concentrates capital on the strongest signals (>= 82% confidence)
                    # Enforces strict 2 concurrent positions cap and capital preservation
                    MAX_PAPER_POSITIONS = 2
                    
                    valid_candidates = []
                    for t, sig in all_signals.items():
                        if not sig.get("Ensemble Voter", {}).get("is_confident"):
                            continue
                        conf = sig.get("Ensemble Voter", {}).get("confidence", 0.0)
                        if self.positions.get(t):
                            continue
                            
                        # --- SMART HYBRID ARCHITECTURE ---
                        # Dynamic Confidence Scaling
                        pred = sig.get("Ensemble Voter", {}).get("prediction")
                        dynamic_threshold = 0.82

                        # 1. Macro Regime Adjustment
                        if pred == 1 and self.market_regime == "BEARISH":
                            dynamic_threshold = 0.895  # Calibrated: High bar in Bear market, but lets top momentum (e.g. 90%+) through
                        elif pred == 0 and self.market_regime == "BULLISH":
                            dynamic_threshold = 0.895  # Calibrated: High bar to go SHORT in Bull market
                        elif pred == 1 and self.market_regime == "BULLISH":
                            dynamic_threshold = 0.80  # Easier to go LONG in Bull
                        elif pred == 0 and self.market_regime == "BEARISH":
                            dynamic_threshold = 0.80  # Easier to go SHORT in Bear
                            
                        # 2. Choppiness Adjustment
                        adx_val = sig.get("ADX_14", 25.0)
                        chop_val = sig.get("CHOP_14", 50.0)
                        if adx_val < 20.0 or chop_val > 50.0:
                            # Raise threshold moderately if market is choppy
                            dynamic_threshold = max(dynamic_threshold, 0.875)

                        # Final Confidence Gate
                        if conf < dynamic_threshold:
                            if adx_val < 20.0 or chop_val > 50.0:
                                logger.info(f"🚫 Smart Hybrid Filter: Skipped {t} (Conf {conf*100:.1f}% < Req {dynamic_threshold*100:.1f}%) due to CHOPPY market.")
                            elif (pred == 1 and self.market_regime == "BEARISH") or (pred == 0 and self.market_regime == "BULLISH"):
                                logger.info(f"🚫 Smart Hybrid Filter: Skipped {t} (Conf {conf*100:.1f}% < Req {dynamic_threshold*100:.1f}%) fighting Macro Regime.")
                            continue

                        # Minimum Volatility (ATR %) Gate (Filter out slow stagnant movers like IRFC)
                        atr_val = sig.get("ATR_14", 0.0)
                        last_price = sig.get("last_price", 0.0)
                        atr_pct = (atr_val / last_price * 100) if last_price > 0 else 0.0
                        if atr_pct > 0 and atr_pct < 0.15:
                            logger.info(f"🚫 Volatility Gate: Skipped {t} (Conf {conf*100:.1f}%) because ATR is too low ({atr_pct:.2f}% < 0.15%). Insufficient range for intraday target.")
                            continue

                        # 3. RELATIVE STRENGTH (RS vs Nifty 50) GATE:
                        # For LONGS: require RS > 0 in Bearish/Neutral regimes (must be outperforming)
                        # For SHORTS: require RS <= 0 in Bullish/Neutral regimes (must be underperforming)
                        rs_val = sig.get("Relative_Strength_vs_Index", 0.0)
                        if pred == 1 and self.market_regime in ["BEARISH", "NEUTRAL"] and rs_val < 0.0:
                            logger.info(f"🚫 Relative Strength Gate: Skipped LONG {t} (Conf {conf*100:.1f}%) because RS vs Nifty is negative ({rs_val*100:+.2f}%). Lagging index.")
                            continue
                        # For SHORTS: MUST be lagging the index (RS <= 0). Never short a stock demonstrating positive relative strength
                        elif pred == 0 and rs_val > 0.0:
                            logger.info(f"🚫 Relative Strength Gate: Skipped SHORT {t} (Conf {conf*100:.1f}%) because RS vs Nifty is positive ({rs_val*100:+.2f}%). Stock is outperforming market.")
                            continue
                            
                        valid_candidates.append((t, sig, conf))

                    valid_candidates.sort(key=lambda x: x[2], reverse=True)
                    confident_signals = [(t, sig) for t, sig, conf in valid_candidates]

                    # CORE SESSION FILTER:
                    # 1. Standard days: 10:15 AM to 1:45 PM IST
                    # 2. Post-Weekend / Post-Holiday days (Monday or multi-day gap): 10:30 AM to 1:45 PM IST
                    # Completely avoids opening traps, overnight gap volatility, and stale prior signals.
                    is_post_gap = (now.weekday() == 0) or (self.last_reset_date is not None and (now.date() - self.last_reset_date).days > 1)
                    min_entry_hour = 10
                    min_entry_minute = 30 if is_post_gap else 15

                    if (now.hour < min_entry_hour) or (now.hour == min_entry_hour and now.minute < min_entry_minute):
                        continue
                    if now.hour >= 15: # Allow swing entries throughout the core market day up to 3:00 PM
                        continue

                    for t, sig in confident_signals:
                        # 0. DAILY PROFIT LOCK CHECK: Do not open new positions if daily target is locked
                        if self.daily_profit_locked and self.daily_profit_locked_date == now.date():
                            logger.info(f"🎯 Daily Profit Locked today. Skipping new entry for {t} to protect gains.")
                            continue

                        # SWING SNIPER CAP: 1 High-Conviction Concentrated Position
                        MAX_SWING_POSITIONS = 1
                        if len(self.positions) >= MAX_SWING_POSITIONS:
                            logger.info(f"📊 Max open swing positions cap reached ({MAX_SWING_POSITIONS}). Holding active swing trade.")
                            break

                        # 1. DAILY STOP-LOSS BLACKLIST: Skip if this ticker hit stop loss earlier today
                        if t in self.daily_stopped_tickers:
                            logger.info(f"🚫 Daily SL Blacklist: Skipped {t} because it stopped out earlier today.")
                            continue

                        # 2. COOLDOWN CHECK: Skip if exited in the last 60 minutes
                        last_exit = self.last_exit_times.get(t)
                        if last_exit and (now - last_exit).total_seconds() < 3600:
                            mins_left = int((3600 - (now - last_exit).total_seconds()) / 60)
                            logger.info(f"🕐 Cooldown active: Skipped {t} ({mins_left}m remaining after recent exit).")
                            continue

                        # 3. SECTOR DIVERSIFICATION CAP: Max 1 open position per sector
                        t_sector = TICKER_SECTORS.get(t, "OTHER")
                        existing_same_sector = None
                        if t_sector != "OTHER":
                            for open_t in self.positions.keys():
                                if TICKER_SECTORS.get(open_t, "OTHER") == t_sector:
                                    existing_same_sector = open_t
                                    break

                        if existing_same_sector:
                            logger.info(f"🚫 Sector Cap: Skipped {t} ({t_sector}) because {existing_same_sector} is already open in this sector.")
                            continue

                        ens = sig.get("Ensemble Voter", {})
                        prediction = ens.get("prediction")
                        confidence = min(1.0, ens.get("confidence", 0.0))
                        
                        if prediction == 1:
                            logger.info(f"🚀 SWING LONG BREAKOUT TRIGGERED for {t} (Conf: {confidence*100:.1f}%)")
                            await self.place_entry_order(t, current_price=sig.get("last_price", 0.0), side="LONG", confidence=confidence)
                        elif prediction == 0:
                            # Intraday MIS Short Breakdown
                            # Strict High-Probability Windows:
                            # 1. Morning Momentum: 9:25 AM to 10:45 AM (Opening range breakdown)
                            # 2. European Open Continuation: 1:15 PM to 1:45 PM (Global trend momentum)
                            # Avoids Midday Lunch Chop (10:46 AM - 1:14 PM) and leaves > 1 hr before 2:45 PM EOD close
                            is_morning_win = (now.hour == 9 and now.minute >= 25) or (now.hour == 10 and now.minute <= 45)
                            is_afternoon_win = (now.hour == 13 and now.minute >= 15) or (now.hour == 13 and now.minute <= 45)

                            if is_morning_win or is_afternoon_win:
                                logger.info(f"🔻 DYNAMIC INTRADAY SHORT TRIGGERED for {t} (Conf: {confidence*100:.1f}%)")
                                await self.place_entry_order(t, current_price=sig.get("last_price", 0.0), side="SHORT", confidence=confidence)
                            elif now.hour >= 14 or (now.hour == 13 and now.minute > 45):
                                logger.info(f"⏰ Skipped SHORT entry for {t} (After 1:45 PM - Insufficient runway before 2:45 PM EOD close).")
                            else:
                                logger.info(f"☕ Skipped SHORT entry for {t} during Midday Low-Volume Chop (10:45 AM - 1:15 PM).")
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
    
    DEFAULT_TICKERS = (
        "RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, LT, M&M, "
        "TATAMOTORS, SUNPHARMA, TATASTEEL, HINDALCO, JSWSTEEL, ADANIENT, "
        "BAJFINANCE, NTPC, SBIN, BHARTIARTL, KOTAKBANK, AXISBANK, "
        "TATAPOWER, BHEL, RVNL, IRFC, SUZLON, ONGC, COALINDIA, GAIL, "
        "TRENT, BEL, HAL, DIXON, SIEMENS, PERSISTENT, COFORGE, HCLTECH, "
        "PNB, IDFCFIRSTB, RECLTD, PFC"
    )
    
    parser.add_argument("--tickers", type=str, default=DEFAULT_TICKERS)
    parser.add_argument("--live", action="store_true", help="Run in REAL money mode (dangerous!)")
    parser.add_argument("--cron", action="store_true", help="Run once and exit (for scheduler)")
    args = parser.parse_args()
    
    # Paper mode is now the DEFAULT for safety
    is_paper = not args.live
    
    trader = LiveTrader([t.strip() for t in args.tickers.split(",")], paper_mode=is_paper)
    asyncio.run(trader.run(run_once=args.cron))
