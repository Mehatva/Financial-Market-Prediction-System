import asyncio
import os
import sys
from datetime import datetime

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager
from src.utils import get_now_ist

async def recalibrate():
    db = DBManager()
    await db.connect()
    
    try:
        async with db.pool.acquire() as conn:
            print("=== PORTFOLIO RECALIBRATION STARTED ===")
            now = get_now_ist().replace(tzinfo=None)
            
            # 1. Fix historical pnl_perc calculations
            print("Fixing historical pnl_perc for all closed trades...")
            # For LONG: (exit - entry) / entry
            await conn.execute("""
                UPDATE trades 
                SET pnl_perc = (exit_price - entry_price) / entry_price
                WHERE status = 'CLOSED' AND type = 'LONG' AND entry_price > 0
            """)
            # For SHORT: (entry - exit) / entry
            await conn.execute("""
                UPDATE trades 
                SET pnl_perc = (entry_price - exit_price) / entry_price
                WHERE status = 'CLOSED' AND type = 'SHORT' AND entry_price > 0
            """)
            print("✔ Trades PnL math corrected.")

            # 2. Force Close any stray OPEN trades
            print("Force-closing all stray OPEN trades...")
            # Net PnL for break-even force-close is actually -entry_charges
            await conn.execute("""
                UPDATE trades 
                SET status = 'CLOSED', 
                    exit_price = entry_price, 
                    exit_time = $1,
                    pnl_perc = 0,
                    net_pnl_val = -entry_charges
                WHERE status = 'OPEN'
            """, now)
            print("✔ All open trades closed (Net PnL adjusted for charges).")

            # 3. Reset PAPER history to baseline
            print(f"Recalibrating PAPER balance to ₹101,197.72...")
            await conn.execute("""
                INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
                VALUES ($1, 'PAPER', 101197.72, 101197.72, 0.0)
            """, now)
            await db.set_state("opening_balance_PAPER", 101197.72)
            await db.set_state("virtual_cash", 101197.72)
            print(f"✔ PAPER recalibrated.")

            # 4. Reset SHADOW history to baseline
            print(f"Recalibrating SHADOW balance to ₹100,000.00...")
            await conn.execute("""
                INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
                VALUES ($1, 'SHADOW', 100000.0, 100000.0, 0.0)
            """, now)
            await db.set_state("opening_balance_SHADOW", 100000.0)
            await db.set_state("shadow_cash", 100000.0)
            
            print(f"✔ SHADOW recalibrated.")
            print("\n=== RECALIBRATION COMPLETE ===")

    except Exception as e:
        print(f"❌ ERROR during recalibration: {e}")
    finally:
        await db.close()

if __name__ == "__main__":
    asyncio.run(recalibrate())
