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
            
            # Ensure 'system_state' table exists
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS system_state (
                    key TEXT PRIMARY KEY,
                    value JSONB,
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # MIGRATION: Add charges columns to 'trades' if they don't exist
            await conn.execute("""
                DO $$ 
                BEGIN 
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='trades' AND column_name='entry_charges') THEN
                        ALTER TABLE trades ADD COLUMN entry_charges DOUBLE PRECISION DEFAULT 0;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='trades' AND column_name='exit_charges') THEN
                        ALTER TABLE trades ADD COLUMN exit_charges DOUBLE PRECISION DEFAULT 0;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='trades' AND column_name='net_pnl_val') THEN
                        ALTER TABLE trades ADD COLUMN net_pnl_val DOUBLE PRECISION DEFAULT 0;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='trades' AND column_name='best_price') THEN
                        ALTER TABLE trades ADD COLUMN best_price DOUBLE PRECISION;
                    END IF;
                    IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='trades' AND column_name='sl_order_id') THEN
                        ALTER TABLE trades ADD COLUMN sl_order_id VARCHAR(255);
                    END IF;
                END $$;
            """)

    async def get_all_tickers(self):
        """Retrieves all tickers and their tokens from the database."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("SELECT symbol, token, exchange FROM tickers WHERE is_active = TRUE")
            return [dict(r) for r in rows]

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

    async def save_trade(self, symbol: str, trade_type: str, price: float, qty: int, portfolio_type: str = "PAPER", sl: float = None, tp: float = None, entry_charges: float = 0.0, best_price: float = None, sl_order_id: str = None):
        """Logs a new trade entry."""
        ticker_id = await self.get_ticker_id(symbol)
        if best_price is None: best_price = price
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                """
                INSERT INTO trades (ticker_id, type, status, entry_price, qty, portfolio_type, stop_loss, take_profit, entry_charges, best_price, sl_order_id)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                RETURNING id
                """,
                ticker_id, trade_type, 'OPEN', price, qty, portfolio_type, sl, tp, entry_charges, best_price, sl_order_id
            )

    async def update_best_price(self, trade_id: int, best_price: float):
        """Updates the peak price reached for a trade (for trailing stop persistence)."""
        async with self.pool.acquire() as conn:
            await conn.execute("UPDATE trades SET best_price = $1 WHERE id = $2", best_price, trade_id)

    async def update_sl_order_id(self, trade_id: int, sl_order_id: str):
        """Updates the stop-loss order ID for an open trade."""
        async with self.pool.acquire() as conn:
            await conn.execute("UPDATE trades SET sl_order_id = $1 WHERE id = $2", sl_order_id, trade_id)

    async def update_trade_sl(self, trade_id: int, stop_loss: float):
        """Updates the stop-loss price for an open trade."""
        async with self.pool.acquire() as conn:
            await conn.execute("UPDATE trades SET stop_loss = $1 WHERE id = $2", stop_loss, trade_id)

    async def close_trade(self, trade_id: int, exit_price: float, pnl_perc: float, exit_charges: float = 0.0, net_pnl_val: float = 0.0):
        """Updates a trade record when it is closed."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE trades 
                SET status = $1, exit_price = $2, exit_time = $3, pnl_perc = $4, exit_charges = $5, net_pnl_val = $6
                WHERE id = $7
                """,
                'CLOSED', exit_price, get_now_ist().replace(tzinfo=None), pnl_perc, exit_charges, net_pnl_val, trade_id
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

    async def get_true_balance(self, portfolio_type: str = "PAPER") -> float:
        """
        Computes the TRUE portfolio balance from first principles:
            True Balance = Starting Capital + SUM(net_pnl_val of all closed trades)

        This is immune to margin-accounting inflation because it never touches
        the in-memory virtual_cash margin math. The DB closed-trade records are
        the single source of truth.
        """
        async with self.pool.acquire() as conn:
            # 1. Get the recorded starting capital (set once on first run)
            starting_capital_raw = await conn.fetchval(
                "SELECT value FROM system_state WHERE key = $1",
                f"paper_starting_capital_{portfolio_type}"
            )
            starting_capital = float(starting_capital_raw) if starting_capital_raw is not None else None

            # 2. Sum all realized PnL for this portfolio type
            total_realized = await conn.fetchval(
                """
                SELECT COALESCE(SUM(net_pnl_val), 0.0)
                FROM trades
                WHERE portfolio_type = $1 AND status = 'CLOSED'
                """,
                portfolio_type
            )

        if starting_capital is None:
            return None  # Not yet initialized

        return float(starting_capital) + float(total_realized)

    async def set_starting_capital(self, amount: float, portfolio_type: str = "PAPER"):
        """
        Stores the starting capital ONCE (on first ever run). Ignored if already set.
        This becomes the immutable baseline for all future balance calculations.
        """
        async with self.pool.acquire() as conn:
            existing = await conn.fetchval(
                "SELECT value FROM system_state WHERE key = $1",
                f"paper_starting_capital_{portfolio_type}"
            )
            if existing is None:
                import json
                await conn.execute(
                    """
                    INSERT INTO system_state (key, value)
                    VALUES ($1, $2)
                    ON CONFLICT (key) DO NOTHING
                    """,
                    f"paper_starting_capital_{portfolio_type}", json.dumps(amount)
                )
                logger.info(f"[{portfolio_type}] Starting capital locked in at ₹{amount:,.2f}")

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
            
            # total_pnl_val is the sum of net_pnl_val from the database
            # This correctly accounts for all entry and exit charges.
            total_realized_pnl = sum([r['net_pnl_val'] or 0.0 for r in closed_trades])
            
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
            
    async def get_model_accuracy_weights(self, lookback_signals: int = 100) -> dict:
        """
        Calculates accuracy-based weights for each sub-model by comparing 
        historical predictions in metadata against actual trade outcomes.
        Returns a dict: {model_name: weight_float}
        """
        if not self.pool:
            return {}
            
        async with self.pool.acquire() as conn:
            # Join signals with trades on ticker_id and time proximity
            rows = await conn.fetch("""
                SELECT s.metadata, t.net_pnl_val, t.type as trade_type
                FROM signals s
                JOIN trades t ON s.ticker_id = t.ticker_id 
                AND t.entry_time BETWEEN s.time AND s.time + INTERVAL '5 minutes'
                WHERE t.status = 'CLOSED'
                ORDER BY s.time DESC
                LIMIT $1
            """, lookback_signals)
            
            if not rows:
                return {
                    "Random Forest": 1.0,
                    "Gradient Boosting": 1.0,
                    "Logistic Regression": 1.0,
                    "Candle Pattern GBM": 1.0
                }
                
            model_scores = {"Random Forest": 0, "Gradient Boosting": 0, "Logistic Regression": 0, "Candle Pattern GBM": 0}
            model_counts = model_scores.copy()
            
            for r in rows:
                meta = json.loads(r['metadata']) if isinstance(r['metadata'], str) else r['metadata']
                if not meta: continue
                
                is_win = (r['net_pnl_val'] > 0)
                # If win, correct direction was the trade direction. If loss, opposite.
                correct_dir = 1 if (r['trade_type'] == 'LONG' and is_win) or (r['trade_type'] == 'SHORT' and not is_win) else 0
                if not is_win:
                    correct_dir = 0 if r['trade_type'] == 'LONG' else 1

                for m_name in model_scores.keys():
                    if m_name in meta:
                        pred = meta[m_name].get('prediction')
                        if pred is not None:
                            model_counts[m_name] += 1
                            model_scores[m_name] += 1 if pred == correct_dir else -0.5

            final_weights = {}
            for m_name, score in model_scores.items():
                count = model_counts[m_name]
                accuracy = max(0, score / count) if count > 0 else 0.5
                final_weights[m_name] = round(0.5 + (accuracy * 1.5), 2)
                    
            return final_weights

    async def set_state(self, key: str, value):
        """Saves a value to the system_state table."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO system_state (key, value) VALUES ($1, $2) ON CONFLICT (key) DO UPDATE SET value = $2, updated_at = CURRENT_TIMESTAMP",
                key, json.dumps(value)
            )

    async def get_state(self, key: str, default=None):
        """Retrieves a value from the system_state table."""
        async with self.pool.acquire() as conn:
            val = await conn.fetchval("SELECT value FROM system_state WHERE key = $1", key)
            return json.loads(val) if val is not None else default
