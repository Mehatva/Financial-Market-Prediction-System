import sys
import os
import yfinance as yf
from dotenv import load_dotenv

trades = [
    {"symbol": "TCS", "qty": 2, "entry": 2174.8, "type": "SHORT"},
    {"symbol": "GAIL", "qty": 20, "entry": 173.23, "type": "SHORT"},
    {"symbol": "TATAPOWER", "qty": 31, "entry": 381.85, "type": "SHORT"},
    {"symbol": "SUNPHARMA", "qty": 3, "entry": 1956.2, "type": "SHORT"},
    {"symbol": "RVNL", "qty": 36, "entry": 229.79, "type": "SHORT"}
]

print("--- LIVE PNL ---")
total_pnl = 0
for t in trades:
    ticker = yf.Ticker(f"{t['symbol']}.NS")
    hist = ticker.history(period="1d")
    if not hist.empty:
        ltp = hist['Close'].iloc[-1]
        
        # PNL for SHORT: (entry - ltp) * qty
        pnl = (t['entry'] - ltp) * t['qty']
        total_pnl += pnl
        
        print(f"{t['symbol']} (SHORT): Entry {t['entry']}, LTP {ltp:.2f} | PNL: Rs {pnl:.2f}")

print(f"\nTOTAL GROSS PNL: Rs {total_pnl:.2f}")
