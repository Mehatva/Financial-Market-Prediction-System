import asyncio
import os
import sys

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager
from src.utils import get_now_ist

async def restore_paper():
    db = DBManager()
    await db.connect()
        
    async with db.pool.acquire() as conn:
        print("=== REVERSING PAPER TRADING RESET ===")
        
        # 1. Restore Balance to ₹101,197.72 (Last known good value)
        now = get_now_ist().replace(tzinfo=None)
        print("Restoring PAPER balance to ₹101,197.72...")
        await conn.execute("""
            INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
            VALUES ($1, 'PAPER', 101197.72, 101197.72, 0.0)
        """, now)
        
        # 2. Re-open Paper trades closed in the last 15 minutes
        print("Re-opening Paper trades closed during the repair session...")
        res = await conn.execute("""
            UPDATE trades 
            SET status = 'OPEN', exit_time = NULL, exit_price = NULL, pnl_perc = NULL
            WHERE portfolio_type = 'PAPER' 
            AND status = 'CLOSED' 
            AND exit_time > NOW() - INTERVAL '30 minutes'
        """)
        print(f"Result: {res}")
        
        print("\n=== PAPER PORTFOLIO RESTORED ===")

    await db.close()

if __name__ == "__main__":
    asyncio.run(restore_paper())
