import sqlite3
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from rich import box

def generate_report(db_path="analysis.db"):
    console = Console()
    conn = sqlite3.connect(db_path)
    
    # Load Ticker Mapping
    ticker_map = {}
    try:
        df_tickers = pd.read_sql("SELECT id, symbol FROM tickers", conn)
        ticker_map = dict(zip(df_tickers['id'], df_tickers['symbol']))
    except:
        pass

    for p_type in ['PAPER', 'SHADOW']:
        p_name = p_type.capitalize()
        console.print(Panel(f"[bold blue]{p_name} Portfolio Analysis[/bold blue]", expand=False))
        
        # 1. Daily Summary
        table_daily = f"{p_type.lower()}_daily"
        try:
            df_daily = pd.read_sql(f"SELECT * FROM {table_daily} ORDER BY date DESC", conn)
            if not df_daily.empty:
                table = Table(
                    title=f"📊 {p_name} Daily Performance", 
                    header_style="bold magenta", 
                    box=box.SIMPLE,
                    padding=(0, 1)
                )
                table.add_column("Date", style="cyan", no_wrap=True)
                table.add_column("Initial (₹)", justify="right")
                table.add_column("Final (₹)", justify="right")
                table.add_column("Charges (₹)", justify="right")
                table.add_column("Net PnL (₹)", justify="right")
                table.add_column("PnL %", justify="right")

                for _, row in df_daily.iterrows():
                    pnl_color = "green" if row['pnl_val'] >= 0 else "red"
                    table.add_row(
                        row['date'],
                        f"{row['start_capital']:,.0f}",
                        f"{row['end_capital']:,.0f}",
                        f"₹{row.get('total_charges', 0):,.2f}",
                        f"[{pnl_color}]{row['pnl_val']:+,.2f}[/{pnl_color}]",
                        f"[{pnl_color}]{row['pnl_pct']:+.2f}%[/{pnl_color}]"
                    )
                console.print(table)
        except:
            console.print(f"[yellow]⚠️ No daily data for {p_name}.[/yellow]")

        # 2. Recent Trades
        table_trades = f"{p_type.lower()}_trades"
        try:
            # Show ALL open trades + last 10 closed trades
            df_trades = pd.read_sql(f"SELECT * FROM {table_trades} WHERE status = 'OPEN' OR (status = 'CLOSED' AND date(exit_time) = date('now')) ORDER BY status DESC, entry_time DESC", conn)
            # Fallback if no trades today
            if df_trades.empty:
                df_trades = pd.read_sql(f"SELECT * FROM {table_trades} ORDER BY entry_time DESC LIMIT 10", conn)
            if not df_trades.empty:
                t_table = Table(
                    title=f"🎯 Recent {p_name} Trades", 
                    header_style="bold blue", 
                    box=box.SIMPLE,
                    padding=(0, 1)
                )
                t_table.add_column("Ticker", style="cyan", no_wrap=True)
                t_table.add_column("Type", justify="center")
                t_table.add_column("Hold", justify="center")
                t_table.add_column("Entry (₹)", justify="right")
                t_table.add_column("Exit (₹)", justify="right")
                t_table.add_column("Charges", justify="right")
                t_table.add_column("Net PnL", justify="right")
                t_table.add_column("Status", justify="center")

                for _, row in df_trades.iterrows():
                    # Use net_pnl_val if available, otherwise fallback to raw pnl_perc
                    pnl_val = row.get('net_pnl_val', 0)
                    if pd.isna(pnl_val): pnl_val = 0
                    
                    pnl_raw = row.get('pnl_perc', 0)
                    if pd.isna(pnl_raw): pnl_raw = 0
                    pnl_raw_display = pnl_raw * 100
                    
                    charges = (row.get('entry_charges', 0) or 0) + (row.get('exit_charges', 0) or 0)
                    
                    p_color = "green" if pnl_val >= 0 else "red"
                    t_id = row.get('ticker_id')
                    symbol = ticker_map.get(t_id, str(t_id))
                    
                    # Calculate Hold Duration
                    hold_str = "-"
                    if row.get('entry_time'):
                        try:
                            entry_time = pd.to_datetime(row['entry_time'])
                            exit_time = pd.to_datetime(row['exit_time']) if row.get('exit_time') and not pd.isna(row['exit_time']) else pd.Timestamp.now()
                            diff = exit_time - entry_time
                            minutes = int(diff.total_seconds() // 60)
                            hold_str = f"{minutes}m" if minutes < 60 else f"{minutes//60}h {minutes%60}m"
                        except: pass

                    t_table.add_row(
                        symbol,
                        str(row.get('type', 'LONG')),
                        hold_str,
                        f"{row['entry_price']:,.2f}",
                        f"{row['exit_price']:,.2f}" if row['exit_price'] and not pd.isna(row['exit_price']) else "-",
                        f"₹{charges:.2f}" if row['exit_price'] and not pd.isna(row['exit_price']) else "-",
                        f"[{p_color}]₹{pnl_val:+.2f}[/{p_color}]" if row['exit_price'] and not pd.isna(row['exit_price']) else "-",
                        str(row.get('status', 'OPEN'))
                    )
                console.print(t_table)
            else:
                console.print(f"[yellow]ℹ️ No {p_name} trades recorded yet.[/yellow]")
        except Exception as e:
            console.print(f"[yellow]ℹ️ No {p_name} trade table found.[/yellow]")
        
        console.print("\n")

    conn.close()

if __name__ == "__main__":
    generate_report()
