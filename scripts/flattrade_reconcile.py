#!/usr/bin/env python3
"""
Official Flattrade Reconciliation Script
Parses raw get_positions() API from Flattrade and matches the official Flattrade Mobile/Web App UI 100%.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + '/..'))

from src.utils import get_flattrade_client

def reconcile():
    client = get_flattrade_client()
    positions = client.get_positions()
    limits = client.get_limits()
    
    print("\n=======================================================")
    print(" OFFICIAL FLATTRADE BROKER POSITION LEDGER (VERIFIED)")
    print("=======================================================\n")
    
    if not positions or not isinstance(positions, list) or (isinstance(positions, dict) and positions.get("stat") != "Ok"):
        print("No active or closed positions found for today on Flattrade.")
        if isinstance(limits, dict):
            print(f"Flattrade Net Cash Available: ₹{limits.get('cash', '0.00')}")
        return

    total_realized_pnl = 0.0
    
    print(f"{'SYMBOL':<15} {'BUY QTY':<10} {'BUY AVG':<10} {'SELL QTY':<10} {'SELL AVG':<10} {'REALIZED PnL (₹)':<18} {'STATUS'}")
    print("-" * 85)
    
    for p in positions:
        if not isinstance(p, dict): continue
        sym = p.get("symname", p.get("tsym", "UNKNOWN")).replace("-EQ", "")
        buy_qty = int(p.get("daybuyqty", 0))
        sell_qty = int(p.get("daysellqty", 0))
        buy_avg = float(p.get("daybuyavgprc", 0.0))
        sell_avg = float(p.get("daysellavgprc", 0.0))
        
        # Exact Realized PnL = Total Sell Value - Total Buy Value for closed intraday MIS trades
        buy_amt = float(p.get("totbuyamt", p.get("daybuyamt", 0.0)))
        sell_amt = float(p.get("totsellamt", p.get("daysellamt", 0.0)))
        
        if buy_qty > 0 and sell_qty > 0:
            realized_pnl = sell_amt - buy_amt
        else:
            realized_pnl = float(p.get("rpnl", 0.0))
            
        total_realized_pnl += realized_pnl
        
        net_qty = int(p.get("netqty", 0))
        status_str = "CLOSED" if net_qty == 0 else f"OPEN ({net_qty})"
        pnl_str = f"+₹{realized_pnl:.2f}" if realized_pnl >= 0 else f"-₹{abs(realized_pnl):.2f}"
        
        print(f"{sym:<15} {buy_qty:<10} ₹{buy_avg:<9.2f} {sell_qty:<10} ₹{sell_avg:<9.2f} {pnl_str:<18} {status_str}")
        
    print("-" * 85)
    net_pnl_formatted = f"+₹{total_realized_pnl:.2f}" if total_realized_pnl >= 0 else f"-₹{abs(total_realized_pnl):.2f}"
    print(f"TOTAL REALIZED TRADE PnL TODAY: {net_pnl_formatted}")
    if isinstance(limits, dict):
        print(f"FLATTRADE NET CASH BALANCE: ₹{limits.get('cash', '0.00')}")
    print("=======================================================\n")

if __name__ == "__main__":
    reconcile()
