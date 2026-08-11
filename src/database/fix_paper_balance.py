import asyncio
import os
import sys

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager
from src.utils import get_now_ist

async def fix_balance():
    db = DBManager()
    await db.connect()
    
    # Identify active holdings
    trades = await db.get_active_trades('PAPER')
    holding_value = sum(t['qty'] * t['entry_price'] for t in trades)
    
    # Correct cash = Target Net Worth - Value of Open Positions
    # Last known good net worth was ₹101,197.72
    correct_cash = 101197.72 - holding_value
    
    async with db.pool.acquire() as conn:
        now = get_now_ist().replace(tzinfo=None)
        print(f"Correcting PAPER cash to ₹{correct_cash:,.2f} (Holdings: ₹{holding_value:,.2f})")
        
        # Overwrite the latest history entry to fix the 'trend'
        await conn.execute("""
            INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
            VALUES ($1, 'PAPER', 101197.72, $2, 0.0)
        """, now, correct_cash)
        
    await db.close()

if __name__ == "__main__":
    asyncio.run(fix_balance())
