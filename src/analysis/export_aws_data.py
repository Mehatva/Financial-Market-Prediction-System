import asyncio
import os
import sys
import pandas as pd
from sqlalchemy import create_engine

# Add project root to path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager

async def export_data():
    db = DBManager()
    await db.connect()
    
    async with db.pool.acquire() as conn:
        # Export Trades (Always create file to avoid sync errors)
        trades = await conn.fetch("SELECT * FROM trades WHERE portfolio_type IN ('PAPER', 'SHADOW')")
        df_trades = pd.DataFrame([dict(r) for r in trades]) if trades else pd.DataFrame(columns=["trade_id", "ticker", "portfolio_type", "side", "entry_time", "exit_time", "entry_price", "exit_price", "qty", "status", "pnl_val", "pnl_pct"])
        df_trades.to_csv("trades_export.csv", index=False)
        print(f"✅ Exported {len(df_trades)} trades to trades_export.csv")
        
        # Export Portfolio History
        history = await conn.fetch("SELECT * FROM portfolio_history WHERE portfolio_type IN ('PAPER', 'SHADOW')")
        df_hist = pd.DataFrame([dict(r) for r in history]) if history else pd.DataFrame(columns=["time", "portfolio_type", "total_value", "available_cash", "unrealized_pnl"])
        df_hist.to_csv("history_export.csv", index=False)
        print(f"✅ Exported {len(df_hist)} history records to history_export.csv")
            
    await db.close()

if __name__ == "__main__":
    asyncio.run(export_data())
