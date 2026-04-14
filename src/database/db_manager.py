import os
import asyncpg
import logging
from datetime import datetime
import json
from src.utils import get_now_ist

logger = logging.getLogger(__name__)

class DBManager:
    def __init__(self):
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = os.getenv("DB_PORT", "5432")
        self.database = os.getenv("DB_NAME", "trading_bot")
        self.user = os.getenv("DB_USER", "ayman")
        self.password = os.getenv("DB_PASSWORD", "trading_pass")
        self.pool = None

    async def connect(self):
        """Creates an async connection pool to PostgreSQL."""
        try:
            self.pool = await asyncpg.create_pool(
                user=self.user,
                password=self.password,
                database=self.database,
                host=self.host,
                port=int(self.port)
            )
            logger.info("Connected to PostgreSQL successfully.")
            await self.ensure_tables_exist()
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

    async def close(self):
        """Closes the connection pool."""
        if self.pool:
            await self.pool.close()

    async def ensure_tables_exist(self):
        """Checks if tables exist and runs init_db.sql if necessary."""
        async with self.pool.acquire() as conn:
            # Check if 'tickers' table exists
            table_exists = await conn.fetchval(
                "SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'tickers')"
            )
            if not table_exists:
                logger.info("Database tables not found. Initializing from init_db.sql...")
                try:
                    # Find init_db.sql relative to this file
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    sql_path = os.path.join(base_dir, "init_db.sql")
                    with open(sql_path, "r") as f:
                        sql = f.read()
                    await conn.execute(sql)
                    logger.info("Database initialized successfully.")
                except Exception as e:
                    logger.error(f"Failed to initialize database: {e}")
            else:
                logger.debug("Database tables already exist.")

    async def get_ticker_id(self, symbol: str) -> int:
        """Retrieves or creates a ticker ID for a given symbol."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT id FROM tickers WHERE symbol = $1", symbol)
            if row:
                return row['id']
            # If not exists, insert it
            return await conn.fetchval(
                "INSERT INTO tickers (symbol) VALUES ($1) RETURNING id", symbol
            )

    async def log_signal(self, symbol: str, prediction: int, confidence: float, voter_split: str = None, meta: dict = None):
        """Logs an AI signal to the database."""
        ticker_id = await self.get_ticker_id(symbol)
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO signals (time, ticker_id, prediction, confidence, voter_split, metadata)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (time, ticker_id) DO UPDATE 
                SET prediction = EXCLUDED.prediction, 
                    confidence = EXCLUDED.confidence,
                    metadata = EXCLUDED.metadata
                """,
                get_now_ist().replace(tzinfo=None), ticker_id, prediction, confidence, voter_split, json.dumps(meta) if meta else None
            )

    async def save_trade(self, symbol: str, trade_type: str, price: float, qty: int, portfolio_type: str = "PAPER", sl: float = None, tp: float = None):
        """Logs a new trade entry."""
        ticker_id = await self.get_ticker_id(symbol)
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                """
                INSERT INTO trades (ticker_id, type, status, entry_price, qty, portfolio_type, stop_loss, take_profit)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                RETURNING id
                """,
                ticker_id, trade_type, 'OPEN', price, qty, portfolio_type, sl, tp
            )

    async def close_trade(self, trade_id: int, exit_price: float, pnl_perc: float):
        """Updates a trade record when it is closed."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE trades 
                SET status = $1, exit_price = $2, exit_time = $3, pnl_perc = $4
                WHERE id = $5
                """,
                'CLOSED', exit_price, get_now_ist().replace(tzinfo=None), pnl_perc, trade_id
            )

    async def get_active_trades(self, portfolio_type: str = "PAPER"):
        """Retrieves all currently open trades."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT t.*, tk.symbol 
                FROM trades t
                JOIN tickers tk ON t.ticker_id = tk.id
                WHERE t.status = 'OPEN' AND t.portfolio_type = $1
                """,
                portfolio_type
            )
            return rows

    async def log_portfolio_state(self, total_val: float, cash: float, unrealized_pnl: float, portfolio_type: str = "PAPER"):
        """Logs a snapshot of the portfolio state."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
                VALUES ($1, $2, $3, $4, $5)
                """,
                get_now_ist().replace(tzinfo=None), portfolio_type, total_val, cash, unrealized_pnl
            )

    async def get_latest_balance(self, portfolio_type: str = "PAPER") -> float:
        """Retrieves the latest cash balance for a portfolio."""
        async with self.pool.acquire() as conn:
            val = await conn.fetchval(
                "SELECT available_cash FROM portfolio_history WHERE portfolio_type = $1 ORDER BY time DESC LIMIT 1",
                portfolio_type
            )
            return float(val) if val is not None else None

    async def get_opening_balance(self, portfolio_type: str = "PAPER") -> float:
        """Retrieves the opening net worth for THE CURRENT DAY for return calculations."""
        async with self.pool.acquire() as conn:
            today = get_now_ist().date()
            # 1. Try to find the FIRST entry from TODAY (at or after 9:00 AM)
            val = await conn.fetchval(
                """
                SELECT total_value FROM portfolio_history 
                WHERE portfolio_type = $1 AND CAST(time AS DATE) = $2
                ORDER BY time ASC LIMIT 1
                """,
                portfolio_type, today
            )
            
            if val is not None:
                return float(val)
                
            # 2. Fallback: Get the very last entry from any previous day
            val = await conn.fetchval(
                """
                SELECT total_value FROM portfolio_history 
                WHERE portfolio_type = $1 AND CAST(time AS DATE) < $2
                ORDER BY time DESC LIMIT 1
                """,
                portfolio_type, today
            )
            return float(val) if val is not None else None

    async def get_latest_signal(self, symbol: str) -> dict:
        """Retrieves the latest signal for a given symbol."""
        try:
            ticker_id = await self.get_ticker_id(symbol)
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM signals WHERE ticker_id = $1 ORDER BY time DESC LIMIT 1",
                    ticker_id
                )
                if row:
                    return {
                        "prediction": row['prediction'],
                        "confidence": row['confidence'],
                        "meta": json.loads(row['metadata']) if row['metadata'] else {}
                    }
                return None
        except Exception as e:
            logger.error(f"Error fetching latest signal: {e}")
            return None

    async def get_daily_stats(self, portfolio_type: str = "PAPER") -> dict:
        """Calculates performance statistics for the current day based on closed trades."""
        async with self.pool.acquire() as conn:
            today = get_now_ist().date()
            rows = await conn.fetch(
                """
                SELECT * FROM trades 
                WHERE portfolio_type = $1 AND CAST(entry_time AS DATE) = $2
                """,
                portfolio_type, today
            )
            
            closed_trades = [r for r in rows if r['status'] == 'CLOSED']
            wins = [r for r in closed_trades if (r['pnl_perc'] or 0) > 0]
            losses = [r for r in closed_trades if (r['pnl_perc'] or 0) <= 0]
            
            # total_pnl_val is calculated from exit_price and entry_price * qty
            # This is specifically for REALIZED profit
            total_realized_pnl = sum([((r['exit_price'] - r['entry_price']) * r['qty']) for r in closed_trades if r['exit_price'] and r['entry_price']])
            
            return {
                "trades_count": len(rows),
                "closed_count": len(closed_trades),
                "wins": len(wins),
                "losses": len(losses),
                "total_pnl_val": total_realized_pnl
            }

    async def get_all_daily_trades(self):
        """Retrieves all trades for the current day across all portfolio types."""
        async with self.pool.acquire() as conn:
            today = get_now_ist().date()
            rows = await conn.fetch(
                """
                SELECT t.*, tk.symbol 
                FROM trades t
                JOIN tickers tk ON t.ticker_id = tk.id
                WHERE CAST(t.entry_time AS DATE) = $1
                ORDER BY t.entry_time DESC
                """,
                today
            )
            return [dict(r) for r in rows]
