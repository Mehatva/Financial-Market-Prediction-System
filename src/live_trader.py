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
    get_kotak_client, get_now_ist,
    is_market_open, seconds_until_next_open, IST, is_market_holiday
)
from src.analysis.charges import calculate_indian_equity_charges, get_net_proceeds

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
MAX_DAILY_DRAWDOWN_PCT = 0.05
# NOTE: Leverage, Profit Targets, and Trailing Stops are now dynamically handled
# by the Adaptive Risk Engine (get_adaptive_params) to scale with account size.

ET_TZ = pytz.timezone("Asia/Kolkata")

# Sector mapping to prevent over-concentration in a single sector
TICKER_SECTORS = {
    # IT
    "TCS": "IT", "INFY": "IT",
    # Banking & Financial Services
    "HDFCBANK": "BANKING", "ICICIBANK": "BANKING", "SBIN": "BANKING", "PNB": "BANKING", "IDFCFIRSTB": "BANKING", "IRFC": "BANKING",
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
    # Infrastructure & Capital Goods
    "LT": "INFRA", "BHEL": "INFRA", "GMRINFRA": "INFRA", "RVNL": "INFRA", "ADANIENT": "INFRA",
    # Consumer & Internet
    "ZOMATO": "CONSUMER"
}

class LiveTrader:
    BLACKLIST_TICKERS = {"LT", "NTPC", "IRFC", "TCS", "BHEL", "IOC", "ICICIBANK"}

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
            if mapped in self.BLACKLIST_TICKERS:
                console.print(f"[bold yellow]⚠️ Skipping Blacklisted Ticker (Historically Unprofitable): {mapped}[/bold yellow]")
                continue
            normalized_tickers.append(mapped)
                
        self.tickers = normalized_tickers
        self.angel_info = {}
        self.interval = "15m"
        self.last_heartbeat_date = None
        self.last_reset_date = None
        self.last_hourly_summary_time = None
        self.last_exit_times = {} # {ticker: datetime}
        self.daily_stopped_tickers = set() # Tickers that hit stop-loss today (banned for rest of day)
        self.check_interval = DEFAULT_CHECK_INTERVAL_SECONDS
        self.macro_bias = "NEUTRAL"
        self.shared_market_data = {}
        
        resolved_tickers = []
        for t in self.tickers:
            # Kotak NeoAPI uses symbol strings directly (e.g. 'RELIANCE-EQ').
            # No numeric instrument token lookup is needed.
            asym = f"{t}-EQ" if not t.endswith("-EQ") else t
            self.angel_info[t] = {"symbol": asym, "token": t}
            resolved_tickers.append(t)
        self.tickers = resolved_tickers

        if not self.angel_info:
            console.print("[bold red]CRITICAL: No tickers could be loaded.[/bold red]")
            sys.exit(1)
            
        self.client = get_kotak_client()
        if not self.client:
            console.print("[bold red]CRITICAL: Failed to connect to Kotak NeoAPI. Check .env KOTAK_* credentials.[/bold red]")
            sys.exit(1)
            
        self.predictors = {t: MarketPredictor(params={"ticker": t, "skip_dl": True}) for t in self.tickers}
        self.models_dir = "models/live_trader"
        self.models_loaded_status = {t: False for t in self.tickers}
        
        self.paper_mode = paper_mode
        self.virtual_cash = 100000.0 if paper_mode else 0.0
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
        
        self._cached_account_info = None
        self._last_account_info_time = 0
        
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
        
        # Pre-load Models
        loaded_count = 0
        for t in self.tickers:
            t_dir = os.path.join(self.models_dir, t)
            scaler_path = os.path.join(t_dir, "scaler.pkl")
            
            if os.path.exists(scaler_path):
                mtime = os.path.getmtime(scaler_path)
                last_train = datetime.fromtimestamp(mtime, tz=ET_TZ)
                age_days = (get_now_ist() - last_train).days
                if age_days < 30:
                    try:
                        self.predictors[t].load_models(t_dir)
                        self.models_loaded_status[t] = True
                        loaded_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to load cached models for {t}: {e}")
        console.print(f"[green]✔ Persistent Models Loaded for {loaded_count}/{len(self.tickers)} tickers.[/green]")

    def get_adaptive_params(self, portfolio_value: float) -> dict:
        """
        Hyper-Aggressive Scalping Engine: Adjusted for rapid intraday scalping.
        Actively locks in small profits to avoid drawdowns on reversals.
        """
        if portfolio_value < 30000:
            return {
                "leverage": 4,
                "max_alloc": 0.35,
                "tp_pct": 0.006,  # Target 0.6% gross per scalp
                "sl_pct": 0.004,  # Cut losses at 0.4%
                "trail_activation_pct": 0.003, # Activate safety net at 0.3% profit
                "trail_callback_pct": 0.0015   # Close if it dips 0.15% from peak
            }
        else:
            return {
                "leverage": 3,
                "max_alloc": 0.20,
                "tp_pct": 0.006,
                "sl_pct": 0.004,
                "trail_activation_pct": 0.003,
                "trail_callback_pct": 0.0015
            }

    def _is_event_window(self) -> bool:
        """Checks if current time is within +/- 15 mins of a major macro event in calendar.json."""
        try:
            import json
            with open("calendar.json", "r") as f:
                cal = json.load(f)
            now = get_now_ist()
            for event in cal.get("events", []):
                try:
                    event_time = datetime.fromisoformat(event["time"])
                    if abs((now - event_time).total_seconds()) <= 900: # 15 mins
                        return True
                except ValueError:
                    pass
            return False
        except FileNotFoundError:
            return False
        except Exception as e:
            logger.error(f"Failed to check calendar events: {e}")
            return False

    def _calculate_kelly_size(self, confidence: float, params: dict) -> float:
        """
        Calculates optimal position size using the Half-Kelly Criterion.
        f* = W - ((1 - W) / R)
        where W = win probability (confidence), R = Reward/Risk ratio.
        """
        w = max(0.01, min(0.99, confidence))
        r = params["tp_pct"] / params["sl_pct"] if params.get("sl_pct", 0) > 0 else 2.0
        
        kelly_f = w - ((1 - w) / r)
        
        # Apply Half-Kelly dampener (standard institutional practice)
        half_kelly = kelly_f * 0.5
        
        # True Dynamic Allocation: Max cap raised to 40% for extremely high conviction
        # Minimum allocation set to 2% to allow very small pilot entries
        allocation_pct = min(half_kelly, 0.40)
        allocation_pct = max(0.02, allocation_pct)
        return allocation_pct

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
        await self._save_paper_state()
        await self._save_shadow_state()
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
                    self.virtual_cash = float(state.get("virtual_cash", 100000.0))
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

    async def _sync_memory_with_db(self):
        try:
            portfolio_type = "PAPER" if self.paper_mode else "LIVE"
            paper_trades = await self.db.get_active_trades(portfolio_type)
            db_symbols = {t['symbol']: t for t in paper_trades}
            
            for sym, t in db_symbols.items():
                if sym not in self.positions:
                    logger.warning(f"🔄 MEMORY SYNC: Injecting missing OPEN trade for {sym} from DB.")
                self.positions[sym] = {
                    "id": t['id'], "qty": int(t['qty']), "entry_price": float(t['entry_price'] or 0.0),
                    "type": t['type'], "sl": float(t['stop_loss']) if t.get('stop_loss') else None,
                    "tp": float(t['take_profit']) if t.get('take_profit') else None,
                    "entry_time": t['entry_time'], "entry_charges": float(t['entry_charges'] or 0.0),
                    "best_price": float(t['best_price']) if t.get('best_price') else float(t['entry_price'] or 0.0),
                    "leverage": int(t.get('leverage') or 3), "sl_order_id": t.get('sl_order_id')
                }
            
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
                    "id": t['id'], "qty": int(t['qty']), "entry_price": float(t['entry_price'] or 0.0),
                    "type": t['type'], "entry_time": t['entry_time'], "entry_charges": float(t['entry_charges'] or 0.0),
                    "best_price": float(t['best_price']) if t.get('best_price') else float(t['entry_price'] or 0.0),
                    "leverage": int(t.get('leverage') or 3)
                }
        except Exception as e:
            logger.error(f"Failed to sync memory with DB: {e}")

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

            portfolio_type = "PAPER" if self.paper_mode else "LIVE"

            # --- TRUE BALANCE RECOVERY (DB source of truth) ---
            # Lock in starting capital on first-ever run (idempotent — ignored if already set)
            await self.db.set_starting_capital(10000.0, portfolio_type)

            true_bal = await self.db.get_true_balance(portfolio_type)
            if true_bal is not None:
                self.virtual_cash = true_bal
                logger.info(f"[{portfolio_type}] True balance loaded from DB: ₹{true_bal:,.2f}")
            else:
                # Fallback for very first boot before any trades exist
                self.virtual_cash = 10000.0
                await self.db.log_portfolio_state(self.virtual_cash, self.virtual_cash, 0.0, portfolio_type)
                
            paper_trades = await self.db.get_active_trades(portfolio_type)
            self.positions = {}
            for t in paper_trades:
                sym = t['symbol']
                if sym in self.positions:
                    logger.warning(f"⚠️ Multiple active {portfolio_type} positions found for {sym}! Using latest.")
                self.positions[sym] = {
                    "id": t['id'],
                    "qty": t['qty'],
                    "entry_price": t['entry_price'],
                    "type": t['type'],
                    "sl": t['stop_loss'],
                    "tp": t['take_profit'],
                    "entry_time": t['entry_time'],
                    "entry_charges": t.get('entry_charges', 0),
                    "best_price": t.get('best_price', t['entry_price']),
                    "leverage": t.get('leverage', 3)
                }
            
            # --- SHADOW TRUE BALANCE RECOVERY ---
            await self.db.set_starting_capital(10000.0, "SHADOW")
            true_shadow = await self.db.get_true_balance("SHADOW")
            if true_shadow is not None:
                self.shadow_cash = true_shadow
                logger.info(f"[SHADOW] True balance loaded from DB: ₹{true_shadow:,.2f}")
            else:
                self.shadow_cash = 10000.0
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
            
            # --- BROKER RECONCILIATION ENGINE (GHOST TRADE PREVENTION) ---
            if not self.paper_mode:
                try:
                    logger.info("Starting Broker Reconciliation (Ghost Trade Detection)...")
                    kotak_positions_resp = await self._retry_wrapper(self.client.positions)
                    # Kotak NeoAPI returns: {"data": [...], "stat": "Ok"}
                    pos_data = []
                    if isinstance(kotak_positions_resp, dict):
                        pos_data = kotak_positions_resp.get("data") or []
                    elif isinstance(kotak_positions_resp, list):
                        pos_data = kotak_positions_resp

                    for p in pos_data:
                        # Kotak field: tsym (e.g. "RELIANCE-EQ"), netqty (string)
                        raw_sym = p.get("tsym", p.get("symbolname", ""))
                        # Strip -EQ suffix to match internal ticker keys
                        sym = raw_sym.replace("-EQ", "") if raw_sym.endswith("-EQ") else raw_sym
                        try:
                            net_qty = int(float(p.get("netqty", 0)))
                        except (ValueError, TypeError):
                            net_qty = 0
                        if net_qty != 0:
                            # We have an open intraday position in Kotak
                            if sym not in self.positions:
                                logger.error(f"🚨 GHOST TRADE DETECTED: {sym} ({net_qty} shares) exists in Kotak but NOT in DB! Adopting it.")
                                side = "LONG" if net_qty > 0 else "SHORT"
                                qty = abs(net_qty)
                                # Kotak field names: buyavgprc / sellavgprc
                                avg_price_key = "buyavgprc" if side == "LONG" else "sellavgprc"
                                entry_price = float(p.get(avg_price_key, p.get("netprc", p.get("ltp", 0))) or 0)
                                
                                # Insert into DB
                                ticker_id_rec = await self.db.pool.fetchval("SELECT id FROM tickers WHERE symbol = $1", sym)
                                if ticker_id_rec:
                                    new_id = await self.db.record_trade(
                                        ticker_id_rec, side, qty, entry_price, 0.0, 0.0,
                                        status="OPEN", portfolio_type="LIVE", entry_charges=0.0, leverage=3
                                    )
                                    # Adopt into memory immediately
                                    self.positions[sym] = {
                                        "id": new_id,
                                        "qty": qty,
                                        "entry_price": entry_price,
                                        "type": side,
                                        "sl": 0.0,
                                        "tp": 0.0,
                                        "entry_time": get_now_ist(),
                                        "entry_charges": 0.0,
                                        "best_price": entry_price,
                                        "leverage": 3
                                    }
                                    logger.info(f"✔ Adopted ghost trade {sym} successfully into LIVE portfolio.")
                except Exception as ex:
                    logger.error(f"Broker Reconciliation failed: {ex}")

            logger.info(f"✔ Recovery Complete: Loaded {len(self.positions)} Paper and {len(self.shadow_positions)} Shadow positions from DB.")
            if self.shadow_positions:
                logger.info(f"Open Shadow Tickers: {list(self.shadow_positions.keys())}")
        except Exception as e:
            logger.error(f"Failed to load state from DB: {e}")

    async def _calculate_shadow_equity(self):
        # 1. Always recover TRUE Cash from DB first to drop any margin-math inflation
        true_shadow_cash = await self.db.get_true_balance("SHADOW")
        if true_shadow_cash is None:
            true_shadow_cash = self.shadow_cash
            
        equity = true_shadow_cash
        for t, pos in self.shadow_positions.items():
            ep = float(pos.get('entry_price') or 0.0)
            price = pos.get('ltp')
            if not price or price <= 0:
                price = ep
                
            qty = pos['qty']
            entry_val = ep * qty
            
            if pos.get('type', 'LONG') == 'LONG':
                net_val = get_net_proceeds(qty, price, side="SELL", is_intraday=True)
                unrealized = net_val - entry_val
                equity += unrealized
            else:
                net_cost_to_cover = get_net_proceeds(qty, price, side="BUY", is_intraday=True)
                unrealized = entry_val - net_cost_to_cover
                equity += unrealized
                
        self.shadow_cash = true_shadow_cash # Sync it up
        return equity

    async def _execute_shadow_hedge(self, underlying_ticker: str, pos_type: str, dollar_amount: float, beta: float):
        hedge_ticker = "NIFTYBEES.NS"
        if beta <= 0: return
        hedge_amount = dollar_amount * beta
        hedge_price = await self.get_live_price(hedge_ticker)
        if hedge_price <= 0: return
        qty = int(hedge_amount // hedge_price)
        if qty < 1: return
        hedge_type = "SHORT" if pos_type == "LONG" else "LONG"
        trade_id = await self.db.save_trade(hedge_ticker, hedge_type, hedge_price, qty, "SHADOW_HEDGE", entry_charges=0.0)
        hedge_key = f"HEDGE_{underlying_ticker}"
        self.shadow_positions[hedge_key] = {
            "id": trade_id, "type": hedge_type, "qty": qty, "entry_price": hedge_price,
            "best_price": hedge_price, "entry_time": get_now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": 1.0, "leverage": 1, "is_hedge": True, "underlying": underlying_ticker
        }
        console.print(f"[bold magenta]🛡️ BETA HEDGE [{hedge_type}] {hedge_ticker} against {underlying_ticker} (Beta: {beta:.2f})[/bold magenta]")
        await self._save_shadow_state()

    async def _execute_shadow_buy(self, ticker: str, price: float, confidence: float, beta: float = 1.0):
        if ticker in self.shadow_positions or len(self.shadow_positions) >= 3: return
        equity = await self._calculate_shadow_equity()
        params = self.get_adaptive_params(equity)
        leverage = params["leverage"]
        
        allocation_pct = self._calculate_kelly_size(confidence, params)
        
        margin_utilized = sum([(pos['qty'] * pos['entry_price']) / pos.get('leverage', 3) for t, pos in self.shadow_positions.items()])
        free_cash = max(0, self.shadow_cash - margin_utilized)
        available_buying_power = free_cash * leverage
        
        dollar_amount = available_buying_power * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: return
        
        res = calculate_indian_equity_charges(qty, price, "BUY", True)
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
            "leverage": leverage
        }
        console.print(f"[bold cyan]👻 SHADOW BUY [LONG] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold cyan]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW BUY", price, confidence, "AI SIGNAL")
        await self._save_shadow_state()
        await self._execute_shadow_hedge(ticker, "LONG", dollar_amount, beta)

    async def _execute_shadow_short(self, ticker: str, price: float, confidence: float, beta: float = 1.0):
        if ticker in self.shadow_positions or len(self.shadow_positions) >= 3: return
        equity = await self._calculate_shadow_equity()
        params = self.get_adaptive_params(equity)
        leverage = params["leverage"]
        
        allocation_pct = self._calculate_kelly_size(confidence, params)
        
        margin_utilized = sum([(pos['qty'] * pos['entry_price']) / pos.get('leverage', 3) for t, pos in self.shadow_positions.items()])
        free_cash = max(0, self.shadow_cash - margin_utilized)
        available_buying_power = free_cash * leverage
        
        dollar_amount = available_buying_power * allocation_pct
        qty = int(dollar_amount // price)
        if qty < 1: return
        
        res = calculate_indian_equity_charges(qty, price, "SELL", True)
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
            "leverage": leverage
        }
        console.print(f"[bold red]👻 SHADOW SHORT [SHORT] {ticker} at ₹{price:.2f} (Conf: {confidence*100:.1f}%)[/bold red]")
        await telegram_bot.send_trade_alert(ticker, "SHADOW SHORT", price, confidence, "AI SIGNAL")
        await self._save_shadow_state()
        await self._execute_shadow_hedge(ticker, "SHORT", dollar_amount, beta)

    async def _execute_shadow_sell(self, ticker: str, price: float, reason: str = "SIGNAL"):
        pos = self.shadow_positions.get(ticker)
        if not pos or pos.get("is_exiting"): return
        pos["is_exiting"] = True
        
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
            res = calculate_indian_equity_charges(qty, price, "SELL", True)
            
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
            res = calculate_indian_equity_charges(qty, price, "BUY", True)
            pnl = (entry_price - price) / entry_price if entry_price > 0 else 0.0
            net_pnl = (qty * (entry_price - price)) - res["total"]
            self.shadow_cash += net_pnl
            net_pnl_val = net_pnl - pos.get("entry_charges", 0)
            
        await self.db.close_trade(pos["id"], price, pnl, exit_charges=res["total"], net_pnl_val=net_pnl_val)
        del self.shadow_positions[ticker]
        self.last_exit_times[ticker] = get_now_ist()
        
        # Close corresponding hedge if exists
        hedge_key = f"HEDGE_{ticker}"
        if hedge_key in self.shadow_positions:
            h_pos = self.shadow_positions[hedge_key]
            h_price = await self.get_live_price("NIFTYBEES.NS")
            if h_price <= 0: h_price = h_pos.get("entry_price", 1.0)
            h_pnl = (h_price - h_pos["entry_price"]) / h_pos["entry_price"] if h_pos["type"] == "LONG" else (h_pos["entry_price"] - h_price) / h_pos["entry_price"]
            await self.db.close_trade(h_pos["id"], h_price, h_pnl, exit_charges=0.0, net_pnl_val=0.0)
            del self.shadow_positions[hedge_key]
            console.print(f"[bold magenta]🛡️ HEDGE CLOSED for {ticker} at ₹{h_price:.2f} | PnL: {h_pnl*100:.2f}%[/bold magenta]")
        await self.db.set_state("last_exit_times", {k: v.strftime("%Y-%m-%d %H:%M:%S") for k, v in self.last_exit_times.items()})
        
        console.print(f"[bold yellow]👻 SHADOW EXIT {ticker} at ₹{price:.2f} | PnL: {pnl*100:.2f}% | Reason: {reason}[/bold yellow]")
        await telegram_bot.send_trade_alert(ticker, f"SHADOW EXIT ({reason})", price, pnl)
        await self._save_shadow_state()

    async def _update_shadow_positions(self, prices: dict = None):
        now = get_now_ist()
        is_eu_shock_window = (now.hour >= 13)
        is_end_of_day = (now.hour == 14 and now.minute >= 55) or (now.hour >= 15)

        for ticker in list(self.shadow_positions.keys()):
            # END OF DAY SQUARE OFF (2:55 PM)
            if is_end_of_day:
                logger.info(f"⏰ EOD AUTO-SQUARE-OFF triggered for {ticker}")
                await self._execute_shadow_sell(ticker, (prices or {}).get(ticker) or await self.get_live_price(ticker), reason="TIME-OF-DAY EOD EXIT")
                continue

            # Skip hedge positions from standard trailing stop logic, they are closed with underlying
            if ticker.startswith("HEDGE_"): continue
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
            
            # EU Shock Guard: Halve trailing stop limits to fiercely protect profits during EU market open
            if is_eu_shock_window:
                params["trail_activation_pct"] *= 0.5
                params["trail_callback_pct"] *= 0.5
            
            if best_pnl_pct >= params["trail_activation_pct"]:
                callback_pct = abs(best_price - current_price) / best_price if best_price > 0 else 0.0
                if callback_pct >= params["trail_callback_pct"]:
                    # Fee awareness: Ensure trailing stop results in positive net profit (covers fees of ~0.11%)
                    if pnl_pct > 0.0015:
                        await self._execute_shadow_sell(ticker, current_price, reason="TRAILING STOP")
                        continue

            # Fee awareness: Ensure profit target actually covers roundtrip transaction charges
            if pnl_pct >= params["tp_pct"] and pnl_pct > 0.0015:
                await self._execute_shadow_sell(ticker, current_price, reason="PROFIT TARGET")
            elif pnl_pct <= -params["sl_pct"]:
                await self._execute_shadow_sell(ticker, current_price, reason="STOP LOSS")

    async def _update_managed_positions(self, prices: dict = None, signals: dict = None):
        exchange_orders = {}
        if not self.paper_mode:
            try:
                res = await self._retry_wrapper(self.client.order_report)
                if res and res.get("status") and "data" in res:
                    for o in res["data"]:
                        oid = o.get("orderid")
                        if oid:
                            exchange_orders[oid] = o
            except Exception as e:
                logger.error(f"Failed to fetch order book: {e}")

        now = get_now_ist()
        is_eu_shock_window = (now.hour >= 13)
        is_end_of_day = (now.hour == 14 and now.minute >= 55) or (now.hour >= 15)

        for ticker in list(self.positions.keys()):
            # END OF DAY SQUARE OFF (2:55 PM)
            if is_end_of_day:
                logger.info(f"⏰ EOD AUTO-SQUARE-OFF triggered for {ticker}")
                await self.place_exit_order(ticker, reason="TIME-OF-DAY EOD EXIT")
                continue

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
                        res = calculate_indian_equity_charges(qty, exit_price, "SELL", True)
                        net_pnl_val = (qty * exit_price - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
                    else:
                        pnl = (entry_price - exit_price) / entry_price
                        res = calculate_indian_equity_charges(qty, exit_price, "BUY", True)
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
                    await self._save_paper_state()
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
            
            # EU Shock Guard: Halve trailing stop limits to fiercely protect profits during EU market open
            if is_eu_shock_window:
                params["trail_activation_pct"] *= 0.5
                params["trail_callback_pct"] *= 0.5
            
            # Signal Flip Logic (Exit if strong opposite signal appears)
            if signals and ticker in signals:
                sig = signals[ticker].get("Ensemble Voter", {})
                conf = sig.get("confidence", 0.0)
                pred = sig.get("prediction")
                
                # ASYMMETRIC FLIP: Exit if opposite signal is > 55%
                if (pos_type == "LONG" and pred == 0 and conf >= 0.55) or \
                   (pos_type == "SHORT" and pred == 1 and conf >= 0.55):
                    # Always flip on high confidence signal regardless of PnL
                    pnl_raw = (current_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - current_price) / entry_price
                    logger.info(f"🔄 ASYMMETRIC FLIP triggered for {ticker} (Conf: {conf*100:.1f}%, PnL: {pnl_raw*100:.2f}%)")
                    await self.place_exit_order(ticker, reason="SIGNAL FLIP")
                    continue
            
            if variety == "ROBO":
                is_sl = (sl is not None) and ((current_price <= sl) if pos_type == "LONG" else (current_price >= sl))
                is_tp = (tp is not None) and ((current_price >= tp) if pos_type == "LONG" else (current_price <= tp))
                
                if is_sl or is_tp:
                    reason = "STOP LOSS (Exchange)" if is_sl else "PROFIT TARGET (Exchange)"
                    pnl_pct = (current_price - entry_price) / entry_price if pos_type == "LONG" else (entry_price - current_price) / entry_price
                    await self.db.close_trade(pos["id"], current_price, pnl_pct)
                    console.print(f"[bold green]✔ ROBO CLOSED ({reason}): {ticker} @ ~₹{current_price:,.2f}[/bold green]")
                    await telegram_bot.send_trade_alert(ticker, f"BO EXIT ({reason})", current_price, pnl_pct)
                    del self.positions[ticker]
                    await self._save_paper_state()
            else:
                if pos.get("best_price") is None: pos["best_price"] = entry_price
                if pos_type == "LONG":
                    if current_price > pos["best_price"]: 
                        pos["best_price"] = current_price
                        await self.db.update_best_price(pos["id"], current_price)
                    pnl_pct = (current_price - entry_price) / entry_price
                    best_pnl_pct = (pos["best_price"] - entry_price) / entry_price
                    is_sl = (sl is not None) and (current_price <= sl)
                    is_tp = (tp is not None) and (current_price >= tp)
                else: # SHORT
                    if current_price < pos["best_price"]: 
                        pos["best_price"] = current_price
                        await self.db.update_best_price(pos["id"], current_price)
                    pnl_pct = (entry_price - current_price) / entry_price
                    best_pnl_pct = (entry_price - pos["best_price"]) / entry_price
                    is_sl = (sl is not None) and (current_price >= sl)
                    is_tp = (tp is not None) and (current_price <= tp)
                
                best_price = pos["best_price"]
                
                # 🔒 BREAKEVEN LOCK: If peak profit was >= 0.5%, never let it fall below +0.15% (covers broker fees)
                if best_pnl_pct >= 0.005 and pnl_pct <= 0.0015:
                    logger.info(f"🔒 BREAKEVEN LOCK triggered for {ticker} (Peak: {best_pnl_pct*100:.2f}%, Current: {pnl_pct*100:.2f}%)")
                    await self.place_exit_order(ticker, reason="BREAKEVEN LOCK")
                    continue
                
                # Once we are in profit by Trail Activation %, we trail tightly
                if best_pnl_pct >= params["trail_activation_pct"]:
                    # Callback is % from the PEAK
                    callback_pct = abs(best_price - current_price) / best_price if best_price > 0 else 0.0
                    if callback_pct >= params["trail_callback_pct"]:
                        # Fee awareness: Ensure trailing stop yields positive net profit (covers fees of ~0.11%)
                        if pnl_pct > 0.0015:
                            logger.info(f"🛡️ TRAILING STOP triggered for {ticker} (Peak PnL: {best_pnl_pct*100:.2f}%, Current: {pnl_pct*100:.2f}%)")
                            await self.place_exit_order(ticker, reason="TRAILING STOP")
                            continue
                
                if is_sl:
                    await self.place_exit_order(ticker, reason="STOP LOSS")
                elif is_tp:
                    # Fee awareness: Ensure profit target actually covers roundtrip transaction charges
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
                if any(x in err_msg for x in ["TOKEN", "SESSION", "EXPIRED", "INVALID", "UNAUTHORIZED", "AG8001"]):
                    import src.utils
                    src.utils._kotak_instance = None  # Force a fresh Kotak login
                    self.client = get_kotak_client()
                
                if i == retries - 1: raise
                wait = delay * (2 ** i)
                logger.warning(f"Operation failed ({e}). Retrying in {wait}s...")
                await asyncio.sleep(wait)

    async def check_system_health(self) -> bool:
        try:
            if not self.db.pool: await self.db.connect()
            self.client = get_kotak_client()
            if not self.client:
                await telegram_bot.send_error_alert("CRITICAL: API REPAIR FAILED", "Bot could not re-authenticate automatically.", suggested_action="Check .env credentials")
                return False
            return True
        except Exception as e:
            logger.error(f"Self-heal monitor failed: {e}")
            return False

    async def get_account_info(self, prices: dict = None):
        if self.paper_mode:
            # --- TRUE BALANCE: always recompute from DB to avoid margin-math drift ---
            true_cash = await self.db.get_true_balance("PAPER")
            if true_cash is None:
                true_cash = self.virtual_cash  # Fallback pre-first-trade

            # Equity = True Cash + Unrealized PnL on open positions
            equity = true_cash
            for ticker, pos in self.positions.items():
                ep = float(pos.get('entry_price') or 0.0)
                ltp = (prices or {}).get(ticker) or await self.get_live_price(ticker)
                if ltp <= 0: ltp = ep

                qty = pos['qty']
                entry_val = ep * qty
                pos_leverage = float(pos.get('leverage') or 3.0)

                if pos['type'] == "LONG":
                    net_val = get_net_proceeds(qty, ltp, side="SELL", is_intraday=True)
                    unrealized = net_val - entry_val  # gain/loss vs cost basis (no margin math)
                    equity += unrealized
                else:  # SHORT
                    net_cost_to_cover = get_net_proceeds(qty, ltp, side="BUY", is_intraday=True)
                    unrealized = entry_val - net_cost_to_cover
                    equity += unrealized

            # Keep virtual_cash synced so position-sizing math (buying_power) still works
            self.virtual_cash = true_cash
            
            # Calculate actual free cash for accurate Buying Power
            margin_utilized = sum([(pos['qty'] * float(pos.get('entry_price') or 0.0)) / float(pos.get('leverage') or 3.0) for t, pos in self.positions.items()])
            free_cash = max(0, true_cash - margin_utilized)

            return {
                "cash": true_cash,
                "portfolio_value": equity,
                "buying_power": max(0, free_cash * self.get_adaptive_params(equity)["leverage"])
            }
        try:
            import time
            if self._cached_account_info and (time.time() - self._last_account_info_time) < 10:
                return self._cached_account_info

            rms = self.client.limits()
            # Kotak NeoAPI limits() returns a flat dict (NOT nested under 'data'):
            # {'Net': '...', 'MarginUsed': '...', 'UnrealizedMtomPrsnt': '...', ...}
            data = rms if isinstance(rms, dict) else {}
            # Available cash
            cash = float(data.get('Net', 0) or 0)
            # Margin utilised
            utilized = float(data.get('MarginUsed', data.get('AmountUtilizedPrsnt', 0)) or 0)
            # M2M
            m2m_unreal = float(data.get('UnrealizedMtomPrsnt', data.get('UnrealizedMtomPrsnt', 0)) or 0)
            m2m_real   = float(data.get('RealizedMtomPrsnt',   0) or 0)
            equity = cash + utilized + m2m_unreal + m2m_real

            leverage = self.get_adaptive_params(equity)["leverage"]
            self._cached_account_info = {"cash": cash, "portfolio_value": equity, "buying_power": cash * leverage}
            self._last_account_info_time = time.time()
            return self._cached_account_info
        except Exception as e:
            logger.error(f"Failed to fetch account info: {e}")
            if self._cached_account_info:
                return self._cached_account_info
            return {"cash": 0, "buying_power": 0, "portfolio_value": 0}

    async def get_live_price(self, ticker: str) -> float:
        import yfinance as yf
        try:
            # Use yfinance exclusively as Angel One LTP is deprecated and Kotak Neo token fetch is complex
            if False:
                pass
                
            # YFINANCE FALLBACK
            logger.warning(f"Angel One LTP missing or 0.0 for {ticker}. Attempting yfinance fallback...")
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

    async def get_bulk_prices(self, specific_tickers: list = None) -> dict:
        prices = {}
        if specific_tickers is not None:
            all_tracked_tickers = set(specific_tickers)
        else:
            all_tracked_tickers = set(self.tickers).union(self.positions.keys()).union(self.shadow_positions.keys())
        for ticker in all_tracked_tickers:
            price = await self.get_live_price(ticker)
            if price > 0: prices[ticker] = price
        return prices

    async def _limit_chaser(self, ticker: str, side: str, qty: int, max_retries: int = 3) -> str:
        """
        [DISABLED DUE TO DOUBLE-BUY BUG] - Now directly places a MARKET order.
        """
        info = self.angel_info.get(ticker)
        if not info: return None
                
        # Kotak Neo Direct Market Order
        logger.warning(f"Limit Chaser disabled. Placing direct MARKET order for {ticker}.")
        market_params = {
            "exchange_segment": "nse_cm",
            "trading_symbol": f"{ticker}-EQ",
            "transaction_type": "B" if side == "BUY" else "S",
            "order_type": "MKT",
            "product": "MIS",
            "quantity": str(qty),
            "validity": "DAY"
        }
        return await self._retry_wrapper(self.client.place_order, **market_params)

    async def _twap_execute(self, ticker: str, side: str, total_qty: int, expected_price: float, sl_val: float, tp_val: float, info: dict, leverage: float):
        """Executes a large order asynchronously by slicing it into smaller chunks over time."""
        try:
            chunks = 5
            chunk_qty = max(1, total_qty // chunks)
            remaining_qty = total_qty
            filled_qty = 0
            total_cost = 0.0
            
            trans_type = "BUY" if side == "LONG" else "SELL"
            logger.info(f"Starting TWAP for {ticker}: {total_qty} shares in {chunks} chunks.")
            
            for i in range(chunks):
                if remaining_qty <= 0: break
                
                current_chunk = chunk_qty if i < chunks - 1 else remaining_qty
                
                # Execute chunk via Limit Chaser
                await self._limit_chaser(ticker, trans_type, current_chunk)
                fill_price = await self.get_live_price(ticker)
                if fill_price <= 0: fill_price = expected_price
                
                filled_qty += current_chunk
                total_cost += fill_price * current_chunk
                remaining_qty -= current_chunk
                
                logger.info(f"TWAP Chunk {i+1}/{chunks} filled for {ticker}: {current_chunk} @ ₹{fill_price:.2f}")
                
                if remaining_qty > 0:
                    await asyncio.sleep(20) # 20 seconds between chunks
                    
            avg_price = total_cost / filled_qty if filled_qty > 0 else expected_price
            logger.info(f"TWAP Complete for {ticker}: {filled_qty} shares filled at avg price ₹{avg_price:.2f}")
            
            # Recalculate SL/TP based on final avg price
            if side == "LONG":
                sl_abs = round(avg_price - sl_val, 2)
                tp_abs = round(avg_price + tp_val, 2)
            else:
                sl_abs = round(avg_price + sl_val, 2)
                tp_abs = round(avg_price - tp_val, 2)
                
            side_to_charge = "BUY" if side == "LONG" else "SELL"
            res = calculate_indian_equity_charges(filled_qty, avg_price, side_to_charge, True)
            
            # Save final trade to DB
            trade_id = await self.db.save_trade(ticker, side, avg_price, filled_qty, "LIVE", sl_abs, tp_abs, entry_charges=res["total"])
            
            # Place Exchange SL order (STOPLOSS_MARKET — guarantees fill on trigger, no gap risk)
            sl_transactiontype = "SELL" if side == "LONG" else "BUY"
            sl_trigger = round(round(sl_abs / 0.05) * 0.05, 2)
                
            sl_params = {
                "exchange_segment": "nse_cm",
                "trading_symbol": f"{ticker}-EQ",
                "transaction_type": "B" if sl_transactiontype == "BUY" else "S",
                "order_type": "SL-M",
                "product": "MIS",
                "quantity": str(filled_qty),
                "validity": "DAY",
                "trigger_price": str(sl_trigger)
            }
            try:
                sl_order_id = await self._retry_wrapper(self.client.place_order, **sl_params)
                if sl_order_id: await self.db.update_sl_order_id(trade_id, sl_order_id)
            except Exception as e:
                logger.error(f"TWAP: Failed to place SL for {ticker}: {e}")
                
            # Update position in memory
            self.positions[ticker] = {
                "id": trade_id, "qty": filled_qty, "entry_price": avg_price, "best_price": avg_price,
                "symbol": info["symbol"], "token": info["token"], "sl": sl_abs, "tp": tp_abs, 
                "type": side, "variety": "LIVE", "entry_time": get_now_ist(), "entry_charges": res["total"],
                "leverage": leverage, "status": "ACTIVE"
            }
            
            signal = await self.db.get_latest_signal(ticker)
            await telegram_bot.send_trade_alert(ticker, f"TWAP {side} COMPLETE", avg_price, 0.0, "AI SIGNAL", meta=signal.get("meta") if signal else {})
            
        except Exception as e:
            logger.error(f"TWAP execution failed for {ticker}: {e}")
            if self.positions.get(ticker, {}).get("status") == "TWAP_EXECUTING":
                del self.positions[ticker]

    async def place_entry_order(self, ticker: str, current_price: float, side: str = "LONG", confidence: float = 0.0):
        try:
            if ticker in self.positions: return None
            info = self.angel_info.get(ticker)
            if not info: return None
            if current_price <= 0: current_price = await self.get_live_price(ticker)
            if current_price <= 0: return None
            
            # BROAD MARKET VETO (NIFTY 50 Check)
            macro_return = getattr(self, "macro_intraday_return", 0.0)
            if side == "LONG" and macro_return <= -0.006:
                logger.warning(f"🚫 VETO: Suppressed LONG on {ticker}. Nifty 50 is bleeding ({macro_return*100:.2f}%)")
                return None
                    
            account = await self.get_account_info()
            available_cash = account["buying_power"]
            portfolio_value = account["portfolio_value"]
            
            params = self.get_adaptive_params(portfolio_value)
            leverage = params["leverage"]
            
            allocation_pct = self._calculate_kelly_size(confidence, params)
            dollar_amount = available_cash * allocation_pct
            qty = int(dollar_amount // current_price)
            if qty < 1: 
                logger.info(f"Granularity Filter: Skipping {ticker} (Price ₹{current_price} too high for allocated ₹{dollar_amount:.2f})")
                return None
                
            # --- HYPER-AGGRESSIVE SCALPING CHARGE CALCULATION ---
            buy_side = "BUY" if side == "LONG" else "SELL"
            sell_side = "SELL" if side == "LONG" else "BUY"
            
            entry_charges = calculate_indian_equity_charges(qty, current_price, buy_side, is_intraday=True)["total"]
            exit_charges = calculate_indian_equity_charges(qty, current_price, sell_side, is_intraday=True)["total"]
            
            total_charges_expected = entry_charges + exit_charges
            break_even_val_per_share = total_charges_expected / qty
            min_profit_val = break_even_val_per_share * 1.5
            
            # --- DYNAMIC SL/TP CALCULATION ---
            # Default to Adaptive Tier %
            sl_val = current_price * params["sl_pct"]
            tp_val = max(current_price * params["tp_pct"], min_profit_val)
            
            # Use ATR if available for volatility-adjusted stop
            signal = await self.db.get_latest_signal(ticker)
            meta = signal.get("meta") if (signal and signal.get("meta")) else None
            
            if meta and "ATR_14" in meta:
                atr = float(meta["ATR_14"])
                # We use 2.0 * ATR for a balanced stop (approx 2 standard deviations)
                # Cap the SL between 0.75% and 2.5% to avoid extremes
                dynamic_sl = atr * 2.0
                min_sl = current_price * 0.0075
                max_sl = current_price * 0.0125
                sl_val = max(min_sl, min(max_sl, dynamic_sl))
                logger.info(f"🛡️ Volatility-Adjusted SL for {ticker}: ₹{sl_val:.2f} ({sl_val/current_price*100:.2f}% | 2xATR: ₹{atr*2:.2f})")
                
                # Dynamic TP based on ATR
                dynamic_tp = atr * 3.0
                min_tp = current_price * 0.020 # Increased to 2.0% minimum
                max_tp = current_price * 0.050
                tp_val = max(min_tp, min(max_tp, dynamic_tp), min_profit_val)
                logger.info(f"🎯 Volatility-Adjusted TP for {ticker}: ₹{tp_val:.2f} ({tp_val/current_price*100:.2f}% | 3xATR: ₹{atr*3:.2f} | Min Break-Even: ₹{min_profit_val:.2f})")

            if side == "LONG":
                sl_abs = round(current_price - sl_val, 2)
                tp_abs = round(current_price + tp_val, 2)
                trans_type = "BUY"
            else:
                sl_abs = round(current_price + sl_val, 2)
                tp_abs = round(current_price - tp_val, 2)
                trans_type = "SELL"

            if self.paper_mode:
                side_to_charge = "BUY" if side == "LONG" else "SELL"
                res = calculate_indian_equity_charges(qty, current_price, side_to_charge, True)
                trade_id = await self.db.save_trade(ticker, side, current_price, qty, "PAPER", sl_abs, tp_abs, entry_charges=res["total"])
                self.positions[ticker] = {
                    "id": trade_id, "qty": qty, "entry_price": current_price, "best_price": current_price,
                    "symbol": info["symbol"], "token": info["token"], "sl": sl_abs, "tp": tp_abs, 
                    "type": side, "variety": "PAPER", "entry_time": get_now_ist(), "entry_charges": res["total"],
                    "leverage": leverage
                }
                signal = await self.db.get_latest_signal(ticker)
                await telegram_bot.send_trade_alert(ticker, f"PAPER {side}", current_price, confidence, "AI SIGNAL", meta=signal.get("meta") if signal else {})
                
                # Calculate margin blocked (Turnover / Leverage)
                margin_required = (qty * current_price) / leverage
                # We also subtract the entry charges from actual cash
                self.virtual_cash -= (margin_required + res["total"])
                    
                await self._save_paper_state()
                return trade_id

            # LIVE SMART EXECUTION
            order_val = qty * current_price
            if order_val > 100000:
                logger.info(f"TWAP TRIGGERED: Order value ₹{order_val:,.2f} > ₹1,00,000 for {ticker}. Spawning async TWAP.")
                
                # Create a placeholder position to prevent duplicate signals
                self.positions[ticker] = {
                    "id": "TWAP_PENDING", "qty": qty, "entry_price": current_price, "best_price": current_price,
                    "symbol": info["symbol"], "token": info["token"], "sl": 0, "tp": 0, 
                    "type": side, "variety": "LIVE", "entry_time": get_now_ist(), "entry_charges": 0.0,
                    "leverage": leverage, "status": "TWAP_EXECUTING"
                }
                
                # Spawn background task
                asyncio.create_task(self._twap_execute(ticker, side, qty, current_price, sl_val, tp_val, info, leverage))
                return "TWAP_PENDING"

            order_id = await self._limit_chaser(ticker, trans_type, qty)
            fill_price = await self.get_live_price(ticker)
            
            # Robust fill_price fallback to avoid 0.0 or None math errors
            if not fill_price or fill_price <= 0:
                logger.warning(f"Failed to fetch live fill_price for {ticker}. Using trigger price: ₹{current_price}")
                fill_price = current_price
            
            # Recalculate SL/TP based on fill price
            if side == "LONG":
                sl_abs = round(fill_price - sl_val, 2)
                tp_abs = round(fill_price + tp_val, 2)
            else:
                sl_abs = round(fill_price + sl_val, 2)
                tp_abs = round(fill_price - tp_val, 2)

            side_to_charge = "BUY" if side == "LONG" else "SELL"
            res = calculate_indian_equity_charges(qty, fill_price, side_to_charge, True)
            trade_id = await self.db.save_trade(ticker, side, fill_price, qty, "LIVE", sl_abs, tp_abs, entry_charges=res["total"])
            
            # --- PLACE STOPLOSS_MARKET ORDER ON THE EXCHANGE ---
            # Using STOPLOSS_MARKET (not LIMIT) to guarantee fill on trigger.
            # STOPLOSS_LIMIT can be skipped if price gaps past the limit, causing orphaned positions.
            sl_order_id = None
            sl_transactiontype = "SELL" if side == "LONG" else "BUY"
            sl_trigger = round(round(sl_abs / 0.05) * 0.05, 2)
                
            sl_params = {
                "exchange_segment": "nse_cm",
                "trading_symbol": f"{ticker}-EQ",
                "transaction_type": "B" if sl_transactiontype == "BUY" else "S",
                "order_type": "SL-M",
                "product": "MIS",
                "quantity": str(qty),
                "validity": "DAY",
                "trigger_price": str(sl_trigger)
            }
            
            try:
                logger.info(f"Placing exchange-side STOPLOSS_MARKET order for {ticker}: Trigger ₹{sl_trigger} (market fill on trigger)")
                sl_order_id = await self._retry_wrapper(self.client.place_order, **sl_params)
                if sl_order_id:
                    logger.info(f"Exchange stop-loss order placed successfully. ID: {sl_order_id}")
                    await self.db.update_sl_order_id(trade_id, sl_order_id)
            except Exception as e:
                logger.error(f"Failed to place exchange-side stop loss order for {ticker}: {e}")
                await telegram_bot.send_error_alert("STOPLOSS PLACE FAILED", f"Failed to place stop loss order for {ticker}: {e}")

            self.positions[ticker] = {
                "id": trade_id, "qty": qty, "entry_price": fill_price, "sl": sl_abs, "tp": tp_abs, 
                "type": side, "order_id": order_id, "variety": "SMART_LIMIT", "entry_charges": res["total"],
                "leverage": leverage, "sl_order_id": sl_order_id
            }
            signal = await self.db.get_latest_signal(ticker)
            await telegram_bot.send_trade_alert(ticker, f"LIVE {side} (SMART)", fill_price, confidence, "BOT MANAGED", meta=signal.get("meta") if signal else {})
            await self._save_paper_state()
            return trade_id
        except Exception as e:
            import traceback
            logger.error(f"Buy order failed: {e}\n{traceback.format_exc()}")
            await telegram_bot.send_error_alert("ORDER FAILED", f"Failed to buy {ticker}: {e}")
            return None

    async def place_exit_order(self, ticker: str, reason: str = "SIGNAL", confidence: float = 0.0):
        try:
            pos = self.positions.get(ticker)
            if not pos or pos.get("is_exiting"): return False
            pos["is_exiting"] = True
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
                    res = calculate_indian_equity_charges(qty, current_price, "SELL", True)
                    net_pnl_for_cash = (qty * (current_price - entry_price)) - res["total"]
                    self.virtual_cash += net_pnl_for_cash
                    
                    # For Database Log: Net PnL Val = (Exit_Value - Exit_Charges) - (Entry_Value + Entry_Charges)
                    net_pnl_val = (qty * current_price - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
                    pnl = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                else:
                    # For Cash Balance: Net PnL = (Entry_Value - Exit_Value) - Exit_Charges
                    res = calculate_indian_equity_charges(qty, current_price, "BUY", True)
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
                await self._save_paper_state()
                return True

            # Check price before placing live exit order to abort if price is 0.0
            current_price = await self.get_live_price(ticker)
            if not current_price or current_price <= 0:
                current_price = float(pos.get("ltp") or pos.get("entry_price") or 0.0)
            if not current_price or current_price <= 0:
                logger.error(f"Cannot exit {ticker} live position. Aborting exit order - no valid price available.")
                return False

            # --- CANCEL STOP-LOSS ORDER ON EXCHANGE BEFORE EXIT ---
            sl_order_id = pos.get("sl_order_id")
            if sl_order_id:
                try:
                    logger.info(f"Cancelling pending limit SL order {sl_order_id} to switch to Market SL.")
                    await self._retry_wrapper(self.client.cancel_order, order_id=sl_order_id, amo="NO")
                except Exception as e:
                    logger.warning(f"Failed to cancel stop loss order {sl_order_id} for {ticker}: {e}")

            # SMART EXIT (Limit Chaser)
            trans_type = "SELL" if side == "LONG" else "BUY"
            order_id = await self._limit_chaser(ticker, trans_type, qty)
            ltp = await self.get_live_price(ticker)
            
            if ltp <= 0:
                ltp = current_price
            
            if side == "LONG":
                pnl = (ltp - entry_price) / entry_price
                res = calculate_indian_equity_charges(qty, ltp, "SELL", True)
                net_pnl_val = (qty * ltp - res["total"]) - (qty * entry_price + pos.get("entry_charges", 0))
            else:
                pnl = (entry_price - ltp) / entry_price
                res = calculate_indian_equity_charges(qty, ltp, "BUY", True)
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
            await self._save_paper_state()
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

    async def _update_macro_trend(self):
        """Updates the macro trend bias based on Nifty 50 Daily 50-SMA."""
        try:
            import yfinance as yf
            nifty = await asyncio.to_thread(yf.Ticker, "^NSEI")
            df = await asyncio.to_thread(nifty.history, period="100d", interval="1d")
            if len(df) < 50:
                self.macro_bias = "NEUTRAL"
                return
                
            df['SMA_50'] = df['Close'].rolling(window=50).mean()
            last_close = float(df['Close'].iloc[-1])
            today_open = float(df['Open'].iloc[-1])
            sma_50 = float(df['SMA_50'].iloc[-1])
            
            self.macro_intraday_return = (last_close - today_open) / today_open if today_open > 0 else 0.0
            
            if last_close > sma_50:
                self.macro_bias = "BULLISH" # LONG ONLY
            elif last_close < sma_50:
                self.macro_bias = "BEARISH" # SHORT ONLY
            else:
                self.macro_bias = "NEUTRAL"
            
            logger.info(f"Updated Macro Trend Bias: {self.macro_bias} (NIFTY: {last_close:.2f}, Intraday: {self.macro_intraday_return*100:.2f}%)")
        except Exception as e:
            logger.error(f"Failed to update macro trend: {e}")
            self.macro_bias = "NEUTRAL"
            self.macro_intraday_return = 0.0

    async def get_signal(self, ticker: str) -> dict:
        async with self.semaphore:
            try:
                period = "59d" # Max allowed by yfinance for 15m intervals to satisfy rolling windows
                df_raw = await asyncio.to_thread(fetch_stock_data, ticker, period=period, interval=self.interval)
                if df_raw.empty: return {}
                sentiment = await asyncio.to_thread(fetch_news_sentiment, ticker)
                df_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe="hourly", is_live=True, market_data=getattr(self, 'shared_market_data', None))
                if df_features.empty: return {}
                
                # Feature Alignment Check: Force retrain if loaded model features don't match current code
                if self.models_loaded_status.get(ticker, False):
                    data_clean = df_features.copy()
                    if data_clean.index.name in ('Date', 'Datetime'):
                        data_clean = data_clean.reset_index()
                    X_live = data_clean.drop(columns=['Next_Day_Return', 'Target', 'Date', 'Datetime'], errors='ignore')
                    X_live = X_live.select_dtypes(include=[np.number]).astype(np.float32)
                    
                    scaler = self.predictors[ticker].scaler
                    if hasattr(scaler, "feature_names_in_"):
                        scaler_features = list(scaler.feature_names_in_)
                        current_features = list(X_live.columns)
                        
                        # HOTFIX: If the columns are the exact same but just in a different order,
                        # reorder df_features silently instead of forcing a full ML retrain.
                        if set(scaler_features) == set(current_features) and scaler_features != current_features:
                            ordered_cols = scaler_features + [c for c in df_features.columns if c not in scaler_features]
                            df_features = df_features[ordered_cols]
                            current_features = scaler_features
                            
                        if scaler_features != current_features:
                            logger.warning(f"⚠️ Feature mismatch detected for {ticker}! Loaded model expects {len(scaler_features)} features, but current code generates {len(current_features)} features. Forcing retraining...")
                            self.models_loaded_status[ticker] = False

                if not self.models_loaded_status.get(ticker, False):
                    async with self.model_lock:
                        if not self.models_loaded_status.get(ticker, False):
                            # Train on the EXACT SAME 15m interval data to prevent ML Distribution Shift.
                            # We use is_live=False so the last `horizon` rows are dropped and the Target is mathematically pure.
                            df_train_features = await asyncio.to_thread(add_features, df_raw, current_sentiment=sentiment, timeframe="15m", is_live=False, market_data=getattr(self, 'shared_market_data', None))
                            if len(df_train_features) > 100:
                                await asyncio.to_thread(self.predictors[ticker].train_models, df_train_features)
                                t_dir = os.path.join(self.models_dir, ticker)
                                await asyncio.to_thread(self.predictors[ticker].save_models, t_dir)
                                self.models_loaded_status[ticker] = True
                                logger.info(f"✔ Models trained on {len(df_train_features)} 15m rows for {ticker}")
                    
                last_row = df_features.tail(1).copy()
                res = await asyncio.to_thread(self.predictors[ticker].infer_live, last_row, weights=self.model_weights)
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

    def _print_status(self, all_signals: dict, account: dict, current_prices: dict = None):
        mode_prefix = "[PORTFOLIO] " if self.paper_mode else ""
        table = Table(title=f"[bold]{mode_prefix}Live Portfolio Status[/bold] | {get_now_ist().strftime('%H:%M:%S')}")
        table.add_column("Ticker", style="cyan"); table.add_column("Type", style="white")
        table.add_column("Pos", style="white"); table.add_column("Hold", style="white")
        table.add_column("Price", style="white"); table.add_column("Signal", style="white")
        table.add_column("Conf", style="white"); table.add_column("PnL%", style="white")
        
        for ticker in self.tickers:
            pos = self.positions.get(ticker)
            if current_prices:
                ltp = current_prices.get(ticker, all_signals.get(ticker, {}).get("last_price", 0.0))
            else:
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
                qty = pos.get("qty", 0)
                ep = float(pos.get("entry_price") or 0.0)
                
                if qty > 0 and ep > 0:
                    entry_charges = calculate_indian_equity_charges(qty, ep, side, True)["total"]
                    exit_side = "SELL" if side == "LONG" else "BUY"
                    exit_charges = calculate_indian_equity_charges(qty, display_ltp, exit_side, True)["total"]
                    total_charges = entry_charges + exit_charges
                    
                    gross_pnl_inr = (display_ltp - ep) * qty if side == "LONG" else (ep - display_ltp) * qty
                    net_pnl_inr = gross_pnl_inr - total_charges
                    pnl = (net_pnl_inr / (ep * qty)) * 100
                else:
                    # Fallback if qty is 0 (should not happen for live positions)
                    pnl = (((display_ltp - ep) / ep) * 100 if side == "LONG" else ((ep - display_ltp) / ep) * 100) if ep > 0 else 0.0
                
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
                if current_prices:
                    ltp = current_prices.get(t, all_signals.get(t, {}).get("last_price", 0.0))
                else:
                    ltp = all_signals.get(t, {}).get("last_price", 0.0)
                ep = float(p.get("entry_price") or 0.0)
                side = p.get("type")
                qty = 100000 // ep if ep > 0 else 0  # Shadow trades assume 1L fixed allocation
                
                if qty > 0 and ep > 0:
                    entry_charges = calculate_indian_equity_charges(qty, ep, side, True)["total"]
                    exit_side = "SELL" if side == "LONG" else "BUY"
                    exit_charges = calculate_indian_equity_charges(qty, ltp, exit_side, True)["total"]
                    total_charges = entry_charges + exit_charges
                    
                    gross_pnl_inr = (ltp - ep) * qty if side == "LONG" else (ep - ltp) * qty
                    net_pnl_inr = gross_pnl_inr - total_charges
                    pnl = (net_pnl_inr / (ep * qty)) * 100
                else:
                    pnl = (((ltp - ep) / ep if side == "LONG" else (ep - ltp) / ep) * 100) if ep > 0 else 0.0
                    
                st.add_row(t, side, f"₹{ltp:,.2f}", f"[{'green' if pnl>=0 else 'red'}]{pnl:+.2f}%")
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
            # Log account status
            equity = await self._calculate_shadow_equity()
            buying_power = self.shadow_cash * 3
            logger.info(f"STATUS: Cash: {self.shadow_cash:.2f} | Buying Power (3x): {buying_power:.2f} | Total Equity: {equity:.2f}")
            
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
            # COOLDOWN CHECK: Skip if exited in the last 60 minutes
            last_exit = self.last_exit_times.get(ticker)
            cooldown_active = last_exit and (now - last_exit).total_seconds() < 3600
            
            # SHADOW ENTRY THRESHOLD: 0.75
            if p > 0 and conf >= 0.75 and not cooldown_active and is_market_open() and now.hour < 15:
                # 1. Macro Event Blocker
                if self._is_event_window():
                    console.print(f"[bold yellow]⚠️ EVENT PAUSE: Trading blocked for {ticker} due to macro event![/bold yellow]")
                    return sig
                
                # 2. NLP Sentiment Veto
                from src.nlp_sentiment import get_news_sentiment
                news_score = await get_news_sentiment(ticker)
                
                if ens.get("prediction") == 1 and news_score < -0.5:
                    console.print(f"[bold red]🚫 VETO LONG: News sentiment highly negative ({news_score:.2f}) for {ticker}![/bold red]")
                    return sig
                if ens.get("prediction") == 0 and news_score > 0.5:
                    console.print(f"[bold red]🚫 VETO SHORT: News sentiment highly positive ({news_score:.2f}) for {ticker}![/bold red]")
                    return sig
                    
                if ticker in self.daily_stopped_tickers:
                    logger.info(f"🚫 SHADOW SL BLACKLIST: {ticker} blocked after stopping out earlier today.")
                elif self.shadow_circuit_broken_date != now.date():
                    beta = float(sig.get("meta", {}).get("Sector_Beta", 1.0))
                    if ens.get("prediction") == 1: await self._execute_shadow_buy(ticker, p, conf, beta)
                    elif ens.get("prediction") == 0: await self._execute_shadow_short(ticker, p, conf, beta)
            
            await asyncio.sleep(1.5)
            return sig
        return {}

    async def _risk_management_loop(self):
        """High-speed background task that checks trailing stops every 10 seconds."""
        import logging
        logger = logging.getLogger(__name__)
        logger.info("Fast Risk Management Engine initialized (10s intervals).")
        while self.running:
            try:
                if getattr(self, 'db', None) is None or getattr(self.db, 'pool', None) is None:
                    await asyncio.sleep(5)
                    continue
                
                if is_market_open():
                    active_tickers = list(self.positions.keys()) + list(self.shadow_positions.keys())
                    active_tickers = list(set(active_tickers))
                    
                    if active_tickers:
                        current_prices = await self.get_bulk_prices(specific_tickers=active_tickers)
                        if current_prices:
                            await self._update_managed_positions(prices=current_prices, signals=None)
                            await self._update_shadow_positions(prices=current_prices)
                
                await asyncio.sleep(10)
            except Exception as e:
                logger.error(f"Risk Management Loop Error: {e}")
                await asyncio.sleep(10)

    async def run(self, run_once: bool = False):
        console.print(f"\n[bold blue]Starting Portfolio Scanner for {', '.join(self.tickers)}...[/bold blue]")
        if run_once:
            await self._trading_loop(run_once=True)
            return
            
        await asyncio.gather(
            self._trading_loop(run_once=False),
            self._risk_management_loop()
        )

    async def _trading_loop(self, run_once: bool = False):
        first_run = True
        while self.running:
            try:
                if not self.db.pool: await self.db.connect(); await self._load_states_from_db()
                
                # Always synchronize memory with DB at the start of every loop to recover from mid-loop crashes
                await self._sync_memory_with_db()
                
                if first_run:
                    await self._update_model_weights()
                    await self._update_macro_trend()
                    first_run = False
                if not await self.check_system_health(): await self._interruptible_sleep(60); continue
                
                account = await self.get_account_info()
                current_prices = await self.get_bulk_prices()
                
                now = get_now_ist()
                p_type = "PAPER" if self.paper_mode else "LIVE"
                
                # Update shared market data every 15 minutes (or on first run)
                if not getattr(self, 'shared_market_data', None) or (now.minute % 15 == 0 and now.second < 10):
                    try:
                        from src.data_fetcher import fetch_stock_data
                        vix_df = await asyncio.to_thread(fetch_stock_data, "^INDIAVIX", period="59d", interval=self.interval)
                        nifty_df = await asyncio.to_thread(fetch_stock_data, "^NSEI", period="59d", interval=self.interval)
                        self.shared_market_data = {"VIX": vix_df, "NIFTY": nifty_df}
                        logger.info("Updated shared market data (VIX, NIFTY) for feature engineering.")
                    except Exception as e:
                        logger.error(f"Failed to fetch shared market data: {e}")
                
                # Check persistent state on fresh start
                if self.opening_balance is None:
                    # Initialize state from DB
                    await self._load_states_from_db()
                    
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
                        self.daily_profit_locked = True
                        self.daily_profit_locked_date = now.date()
                        logger.info("Restored daily profit target lock: ACTIVE for today.")
                    else:
                        self.daily_profit_locked = False
                        self.daily_profit_locked_date = None

                # Daily Reset (Only once per day)
                if (not self.last_reset_date or self.last_reset_date != now.date()):
                    logger.info("New day detected. Resetting daily state...")
                    
                    # 1. Reset Primary Opening Balance
                    if p_type == "LIVE" and account.get('portfolio_value', 0.0) > 0:
                        self.opening_balance = account.get('portfolio_value')
                        logger.info(f"Synced LIVE opening balance perfectly to broker: ₹{self.opening_balance}")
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
                
                # INTRADAY AUTO SQUARE-OFF (Triggered after 3:15 PM IST)
                is_square_off_time = (now.hour == 15 and now.minute >= 15) or (now.hour > 15)
                if not is_market_holiday() and is_square_off_time:
                    if self.positions or self.shadow_positions:
                        msg = "🕒 <b>INTRADAY SQUARE-OFF (3:15 PM)</b>\nClosing all remaining positions for the day."
                        logger.info(msg)
                        await telegram_bot.send_message(msg)
                        
                        for t in list(self.positions.keys()):
                            await self.place_exit_order(t, reason="AUTO SQUARE-OFF")
                        
                        for t in list(self.shadow_positions.keys()):
                            await self._execute_shadow_sell(t, current_prices.get(t, 0.0), reason="AUTO SQUARE-OFF")
                        
                        account = await self.get_account_info()

                # RISK CIRCUIT BREAKER (Check both Primary and Shadow)
                max_loss_pct = float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", 0.025))
                
                # 1. Primary Portfolio Drawdown
                current_equity = account.get('portfolio_value', 0)
                primary_drawdown = 0
                if self.opening_balance and self.opening_balance > 0 and current_equity > 0:
                    total_charges = self._get_todays_live_charges(current_prices) if getattr(self, 'live_mode', False) else 0
                    true_net_equity = current_equity - total_charges
                    primary_drawdown = (self.opening_balance - true_net_equity) / self.opening_balance
                
                # 2. Shadow Portfolio Drawdown
                shadow_equity = await self._calculate_shadow_equity()
                shadow_opening = self.shadow_opening_balance or 100000.0
                shadow_drawdown = (shadow_opening - shadow_equity) / shadow_opening if shadow_opening > 0 else 0
                
                # IMPORTANT: Only trigger circuit breaker if market is open and we haven't broken today yet
                if is_market_open():
                    paper_broken_today = (self.paper_circuit_broken_date == now.date())
                    shadow_broken_today = (self.shadow_circuit_broken_date == now.date())
                    
                    if primary_drawdown >= max_loss_pct and not paper_broken_today:
                        msg = f"🛑 <b>PRIMARY CIRCUIT BREAKER TRIGGERED</b>\nMax Daily Drawdown: {primary_drawdown*100:.2f}%\nClosing all PRIMARY positions and halting PRIMARY trades."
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
                    self._print_status(all_signals if 'all_signals' in locals() else {}, account, current_prices if 'current_prices' in locals() else None)
                    logger.info("Both circuit breakers active. Sleeping until tomorrow...")
                    await self._interruptible_sleep(3600)
                    continue


                # --- 🎯 DAILY PROFIT TARGET LOCK ("BANK THE WIN") ---
                DAILY_PROFIT_TARGET_INR = 500.0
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
                            f"   - Daily Win Lock: +₹500 Target\n"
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

                if is_market_open() and now.hour == 9 and now.minute >= 16 and self.last_heartbeat_date != now.date():
                    p_type = "PAPER" if self.paper_mode else "LIVE"
                    
                    # Refresh adaptive weights at market open
                    await self._update_model_weights()
                    await self._update_macro_trend()
                    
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
                for t, s in all_signals.items(): s["last_price"] = current_prices.get(t, 0.0)

                await self._update_managed_positions(prices=current_prices, signals=all_signals)
                await self._update_shadow_positions(prices=current_prices)
                self._print_status(all_signals, account, current_prices)
                
                if (is_market_open() or run_once) and self.paper_circuit_broken_date != now.date():
                    for t, sig in all_signals.items():
                        # 0. DAILY PROFIT LOCK CHECK: Stop opening new trades if daily target (+₹500) is locked
                        if self.daily_profit_locked and self.daily_profit_locked_date == now.date():
                            logger.info(f"🎯 Daily Profit Locked today (+₹500 met). Skipping new entry for {t} to protect gains.")
                            continue

                        # CORE SESSION FILTER (10:30 AM to 1:30 PM)
                        # Block new trades outside this window to avoid opening/closing volatility.
                        if now.hour < 10 or (now.hour == 10 and now.minute < 30):
                            continue
                        if now.hour > 13 or (now.hour == 13 and now.minute > 30):
                            continue

                        # MAX OPEN TRADES CAP
                        if len(self.positions) >= 3 and not self.positions.get(t):
                            continue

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
                        if ens.get("is_confident") and not self.positions.get(t):
                            prediction = ens.get("prediction")
                            confidence = min(1.0, ens.get("confidence", 0.0))
                            
                            # MACRO TREND FILTER - Enabled (Protect against trading against the broader market)
                            if prediction == 1 and self.macro_bias == "BEARISH":
                                logger.info(f"Macro Filter Blocked LONG trade on {t} (Market is BEARISH)")
                                continue
                            if prediction == 0 and self.macro_bias == "BULLISH":
                                logger.info(f"Macro Filter Blocked SHORT trade on {t} (Market is BULLISH)")
                                continue

                            if prediction == 1: # LONG
                                await self.place_entry_order(t, side="LONG", current_price=sig.get("last_price", 0.0), confidence=confidence)
                            elif prediction == 0: # SHORT
                                await self.place_entry_order(t, side="SHORT", current_price=sig.get("last_price", 0.0), confidence=confidence)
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
        "RELIANCE, INFY, HDFCBANK, M&M, "
        "TATAMOTORS, SUNPHARMA, TATASTEEL, HINDALCO, JSWSTEEL, ADANIENT, "
        "ZOMATO, TATAPOWER, ONGC, COALINDIA, SBIN, "
        "GAIL, PNB, IDFCFIRSTB, SUZLON, NHPC, GMRINFRA, RVNL"
    )
    
    parser.add_argument("--tickers", type=str, default=DEFAULT_TICKERS)
    parser.add_argument("--live", action="store_true", help="Run in REAL money mode (dangerous!)")
    parser.add_argument("--cron", action="store_true", help="Run once and exit (for scheduler)")
    args = parser.parse_args()
    
    # Paper mode is now the DEFAULT for safety
    is_paper = not args.live
    
    trader = LiveTrader([t.strip() for t in args.tickers.split(",")], paper_mode=is_paper)
    asyncio.run(trader.run(run_once=args.cron))
