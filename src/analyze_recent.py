import asyncio
import os
import sys
from datetime import datetime, timedelta

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager

async def analyze_recent():
    db = DBManager()
    try:
        await db.connect()
    except Exception as e:
        print(f"FAILED to connect to DB: {e}")
        return
        
    async with db.pool.acquire() as conn:
        print("\n=== SYSTEM PERFORMANCE AUDIT (Last 48 Hours) ===")
        
        # 1. Trade Volume and Success
        since = datetime.now() - timedelta(hours=48)
        trades = await conn.fetch("""
            SELECT portfolio_type, type, status, pnl_perc, net_pnl_val, entry_time, exit_time, symbol
            FROM trades t
            JOIN tickers tk ON t.ticker_id = tk.id
            WHERE entry_time >= $1 OR exit_time >= $1
        """, since)
        
        if not trades:
            print("No trades found in the last 48 hours.")
        else:
            for ptype in ['PAPER', 'SHADOW']:
                p_trades = [t for t in trades if t['portfolio_type'] == ptype]
                closed = [t for t in p_trades if t['status'] == 'CLOSED']
                wins = [t for t in closed if (t['pnl_perc'] or 0) > 0]
                losses = [t for t in closed if (t['pnl_perc'] or 0) < 0]
                
                print(f"\n[{ptype}]")
                print(f"  Closed: {len(closed)} | Open: {len(p_trades) - len(closed)}")
                if closed:
                    win_rate = len(wins)/len(closed)*100
                    total_pnl_perc = sum([t['pnl_perc'] or 0 for t in closed]) * 100
                    realized_val = sum([t['net_pnl_val'] or 0.0 for t in closed])
                    print(f"  Win Rate: {win_rate:.1f}%")
                    print(f"  Realized Net PnL: ₹{realized_val:+.2f} (Gross Move: {total_pnl_perc:+.2f}%)")
                
                # Check for extreme confidence values
                signals = await conn.fetch("""
                    SELECT symbol, confidence, time
                    FROM signals s
                    JOIN tickers tk ON s.ticker_id = tk.id
                    WHERE time >= $1 AND confidence > 1.0
                """, since)
                
                if signals:
                    print(f"  ⚠ ALERT: Found {len(signals)} signals with confidence > 1.0!")
                    for s in signals[:3]:
                        print(f"    - {s['symbol']} | Conf: {s['confidence']:.2f} | {s['time']}")

        # 2. Portfolio Equity Check
        history = await conn.fetch("""
            SELECT portfolio_type, total_value, time
            FROM portfolio_history
            WHERE time >= $1
            ORDER BY time DESC
        """, since)
        
        if history:
            print("\nPortfolio Net Worth Trend:")
            for h in history[:10]:
                print(f"  {h['time'].strftime('%m-%d %H:%M')} | {h['portfolio_type']} | ₹{h['total_value']:,.2f}")

    await db.close()

if __name__ == "__main__":
    asyncio.run(analyze_recent())
