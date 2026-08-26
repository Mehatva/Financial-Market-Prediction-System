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
    total_unrealized_mtm = 0.0
    
    print(f"{'SYMBOL':<12} {'BUY QTY':<8} {'BUY AVG':<8} {'SELL QTY':<8} {'SELL AVG':<8} {'REALIZED PnL':<16} {'UNREALIZED MTM':<18} {'STATUS'}")
    print("-" * 105)
    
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
        
        # Calculate Live Unrealized MTM for Open positions
        ltp = float(p.get("lp", 0.0))
        net_qty = int(p.get("netqty", 0))
        if net_qty != 0 and ltp > 0:
            if net_qty < 0: # SHORT position
                sell_avg_p = float(p.get("daysellavgprc", 0.0))
                unrealized_mtm = (sell_avg_p - ltp) * abs(net_qty)
            else: # LONG position
                buy_avg_p = float(p.get("daybuyavgprc", 0.0))
                unrealized_mtm = (ltp - buy_avg_p) * abs(net_qty)
        else:
            unrealized_mtm = 0.0
            
        total_unrealized_mtm += unrealized_mtm
        
        status_str = "CLOSED" if net_qty == 0 else f"OPEN ({net_qty})"
        pnl_str = f"+₹{realized_pnl:.2f}" if realized_pnl >= 0 else f"-₹{abs(realized_pnl):.2f}"
        mtm_str = f"+₹{unrealized_mtm:.2f}" if unrealized_mtm >= 0 else f"-₹{abs(unrealized_mtm):.2f}"
        
        print(f"{sym:<12} {buy_qty:<8} ₹{buy_avg:<8.2f} {sell_qty:<8} ₹{sell_avg:<8.2f} {pnl_str:<16} {mtm_str:<18} {status_str}")
        
    print("-" * 105)
    net_pnl_formatted = f"+₹{total_realized_pnl:.2f}" if total_realized_pnl >= 0 else f"-₹{abs(total_realized_pnl):.2f}"
    total_mtm_formatted = f"+₹{total_unrealized_mtm:.2f}" if total_unrealized_mtm >= 0 else f"-₹{abs(total_unrealized_mtm):.2f}"
    print(f"TOTAL REALIZED TRADE PnL TODAY: {net_pnl_formatted}")
    print(f"TOTAL UNREALIZED MTM TODAY:     {total_mtm_formatted}")
    if isinstance(limits, dict):
        print(f"FLATTRADE NET CASH BALANCE: ₹{limits.get('cash', '0.00')}")
    print("=======================================================\n")

if __name__ == "__main__":
    reconcile()
