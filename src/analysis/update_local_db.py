import sqlite3
import pandas as pd
import os

def load_data(db_path="analysis.db"):
    if not os.path.exists("history_export.csv"):
        print("❌ No history_export.csv found. Sync may have failed.")
        return

    conn = sqlite3.connect(db_path)
    
    # Load tickers mapping
    if os.path.exists("tickers_export.csv"):
        df_tickers = pd.read_csv("tickers_export.csv")
        df_tickers.to_sql("tickers", conn, if_exists="replace", index=False)
        print("✅ Updated ticker mapping.")

    df_hist = pd.read_csv("history_export.csv")
    df_hist['time'] = pd.to_datetime(df_hist['time'])
    df_hist = df_hist.sort_values('time')
    
    # Process history for both portfolios
    for p_type in ['PAPER', 'SHADOW']:
        df_p = df_hist[df_hist['portfolio_type'] == p_type].copy()
        if df_p.empty: continue
        
        df_p['date'] = df_p['time'].dt.date.astype(str)
        daily = df_p.groupby('date').agg({
            'total_value': ['first', 'last'],
        }).reset_index()
        
        daily.columns = ['date', 'start_capital', 'end_capital']
        
        # Correct start_capital to be previous day's end_capital to capture overnight gaps
        daily['start_capital'] = daily['end_capital'].shift(1).fillna(daily['start_capital'])
        
        # NET PNL = (End - Start) - Charges
        try:
            df_trades = pd.read_csv("trades_export.csv")
            # Filter for specific portfolio
            df_trades_p = df_trades[df_trades['portfolio_type'] == p_type].copy()
            
            if not df_trades_p.empty:
                # Ensure exit_time exists and is valid
                df_trades_p['date'] = pd.to_datetime(df_trades_p['exit_time']).dt.date.astype(str)
                
                # Check for charge columns, default to 0 if missing
                cols_to_sum = []
                for c in ['entry_charges', 'exit_charges']:
                    if c in df_trades_p.columns:
                        cols_to_sum.append(c)
                
                if cols_to_sum:
                    daily_charges = df_trades_p.groupby('date')[cols_to_sum].sum().sum(axis=1).reset_index()
                    daily_charges.columns = ['date', 'total_charges']
                    daily = daily.merge(daily_charges, on='date', how='left').fillna(0)
                else:
                    daily['total_charges'] = 0
            else:
                daily['total_charges'] = 0
        except Exception as e:
            if not df_hist.empty: # Only log if there was actually data to process
                print(f"⚠️ Warning: Could not calculate charges for {p_type}: {e}")
            daily['total_charges'] = 0
            
        # NET PNL = (End - Start)
        # Note: charges are already subtracted from total_value in live_trader.py
        daily['pnl_val'] = (daily['end_capital'] - daily['start_capital'])
        daily['pnl_pct'] = (daily['pnl_val'] / daily['start_capital'] * 100).round(2)
        
        table_name = f"{p_type.lower()}_daily"
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table_name} (date TEXT PRIMARY KEY, start_capital REAL, end_capital REAL, pnl_val REAL, pnl_pct REAL, total_charges REAL)")
        
        # SCHEMA MIGRATION: Ensure total_charges column exists
        try:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN total_charges REAL DEFAULT 0")
        except sqlite3.OperationalError:
            pass # Already exists
        
        for _, row in daily.iterrows():
            conn.execute(f'''
                INSERT INTO {table_name} (date, start_capital, end_capital, pnl_val, pnl_pct, total_charges)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    start_capital=excluded.start_capital,
                    end_capital=excluded.end_capital,
                    pnl_val=excluded.pnl_val,
                    pnl_pct=excluded.pnl_pct,
                    total_charges=excluded.total_charges
            ''', (row['date'], row['start_capital'], row['end_capital'], row['pnl_val'], row['pnl_pct'], row['total_charges']))
    
    # Load trades if file exists
    if os.path.exists("trades_export.csv"):
        df_trades = pd.read_csv("trades_export.csv")
        for p_type in ['PAPER', 'SHADOW']:
            table_name = f"{p_type.lower()}_trades"
            df_filtered = df_trades[df_trades['portfolio_type'] == p_type]
            df_filtered.to_sql(table_name, conn, if_exists="replace", index=False)
            print(f"✅ Loaded {len(df_filtered)} {p_type} trades into local DB.")
    else:
        print("ℹ️ No trades to load.")

    conn.commit()
    conn.close()
    print("✅ Local analysis database updated.")

if __name__ == "__main__":
    load_data()
