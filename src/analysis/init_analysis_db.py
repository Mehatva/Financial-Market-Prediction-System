import sqlite3
import os

def init_db(db_path="analysis.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Table for daily aggregated performance
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS daily_performance (
            date TEXT PRIMARY KEY,
            start_capital REAL,
            end_capital REAL,
            pnl_val REAL,
            pnl_pct REAL,
            trade_count INTEGER,
            win_count INTEGER,
            loss_count INTEGER,
            max_drawdown REAL
        )
    ''')

    # Table for detailed trade logs (mirrored from AWS but with extra analysis fields)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS trade_log (
            trade_id INTEGER PRIMARY KEY,
            ticker TEXT,
            portfolio_type TEXT,
            side TEXT,
            entry_time TEXT,
            exit_time TEXT,
            entry_price REAL,
            exit_price REAL,
            qty INTEGER,
            gross_pnl REAL,
            net_pnl REAL,
            pnl_pct REAL,
            duration_minutes REAL,
            exit_reason TEXT,
            confidence REAL
        )
    ''')

    conn.commit()
    conn.close()
    print(f"✅ Local analysis database initialized at {db_path}")

if __name__ == "__main__":
    init_db()
