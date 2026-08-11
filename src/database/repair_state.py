import asyncio
import os
import sys

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager
from src.utils import get_now_ist

async def aggressive_repair():
    db = DBManager()
    await db.connect()
        
    async with db.pool.acquire() as conn:
        print("=== AGGRESSIVE REPAIR INITIATED ===")
        
        # 1. Delete all history for today that might be corrupted
        print("Wiping corrupted portfolio history...")
        res = await conn.execute("DELETE FROM portfolio_history WHERE total_value > 500000 OR available_cash > 500000")
        print(f"Deleted {res} corrupted history entries.")
        
        # 2. Reset Portfolio Balances to ₹100,000
        now = get_now_ist().replace(tzinfo=None)
        for ptype in ['PAPER', 'SHADOW']:
            print(f"Inserting clean ₹100,000 start for {ptype}...")
            await conn.execute("""
                INSERT INTO portfolio_history (time, portfolio_type, total_value, available_cash, unrealized_pnl)
                VALUES ($1, $2, $3, $4, 0.0)
            """, now, ptype, 100000.0, 100000.0)
            
        # 3. Ensure all trades are CLOSED
        print("Closing all trades in DB...")
        await conn.execute("UPDATE trades SET status = 'CLOSED' WHERE status = 'OPEN'")

    await db.close()
    
    # 4. Wipe local JSON states
    print("Wiping local JSON state files...")
    for f in ["paper_portfolio_state.json", "shadow_portfolio_state.json"]:
        if os.path.exists(f):
            os.remove(f)
            print(f"Removed {f}")

    print("=== REPAIR COMPLETE ===")

if __name__ == "__main__":
    asyncio.run(aggressive_repair())
