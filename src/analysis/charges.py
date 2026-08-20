import math

def calculate_indian_equity_charges(qty, price, side="BUY", is_intraday=True, broker="KOTAK"):
    """
    Calculates the precise charges for Indian Equity trades.
    Returns a dictionary with the breakdown and total.
    """
    turnover = qty * price
    
    # 1. Brokerage: 
    if broker.upper() == "FLATTRADE":
        brokerage = 0.0
    else: # Default to KOTAK
        if is_intraday:
            # Kotak Neo API Trades charge ₹49 per scrip on the SELL side.
            brokerage = 49.0 if side.upper() == "SELL" else 0.0
        else:
            brokerage = 0.0 # Delivery is free
        
    # 2. STT (Securities Transaction Tax)
    # Intraday: 0.025% on SELL side only
    # Delivery: 0.1% on BOTH sides
    if is_intraday:
        stt = turnover * 0.00025 if side.upper() == "SELL" else 0.0
    else:
        stt = turnover * 0.001
        
    # 3. Transaction Charges (NSE): 0.00345%
    trans_charges = turnover * 0.0000345
    
    # 4. SEBI Charges: ₹10 / Crore (0.0001%)
    sebi_charges = turnover * 0.000001
    
    # 5. Stamp Duty (on BUY side only)
    # Intraday: 0.003%
    # Delivery: 0.015%
    if side.upper() == "BUY":
        if is_intraday:
            stamp_duty = turnover * 0.00003
        else:
            stamp_duty = turnover * 0.00015
    else:
        stamp_duty = 0.0
        
    # 6. DP Charges (Only for Delivery SELL)
    # Fixed ₹13.5 + 18% GST = ₹15.93 per scrip per day
    dp_charges = 15.93 if (not is_intraday and side.upper() == "SELL") else 0.0
        
    # 7. GST: 18% on (Brokerage + Transaction Charges + SEBI Charges)
    gst = (brokerage + trans_charges + sebi_charges) * 0.18
    
    total_charges = brokerage + stt + trans_charges + sebi_charges + stamp_duty + gst + dp_charges
    
    return {
        "turnover": turnover,
        "brokerage": brokerage,
        "stt": stt,
        "transaction_charges": trans_charges,
        "sebi_charges": sebi_charges,
        "stamp_duty": stamp_duty,
        "dp_charges": dp_charges,
        "gst": gst,
        "total": total_charges
    }

def get_net_proceeds(qty, price, side="BUY", is_intraday=True, broker="KOTAK"):
    """
    Returns the final cash impact of a trade.
    For BUY: Total cost (Turnover + Charges) - used to subtract from cash.
    For SELL: Net proceeds (Turnover - Charges) - used to add to cash.
    """
    charges = calculate_indian_equity_charges(qty, price, side, is_intraday, broker)
    if side.upper() == "BUY":
        return charges["turnover"] + charges["total"]
    else:
        return charges["turnover"] - charges["total"]

if __name__ == "__main__":
    # Test for ₹1,00,000 Intraday Buy
    res = calculate_indian_equity_charges(100, 1000, "BUY", True)
    print("₹1L Intraday BUY Charges:")
    for k, v in res.items():
        print(f"  {k:20}: ₹{v:.2f}")
        
    # Test for ₹1,00,000 Intraday Sell
    res = calculate_indian_equity_charges(100, 1000, "SELL", True)
    print("\n₹1L Intraday SELL Charges:")
    for k, v in res.items():
        print(f"  {k:20}: ₹{v:.2f}")
