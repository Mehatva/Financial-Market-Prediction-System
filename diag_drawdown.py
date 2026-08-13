import asyncio
import os
import asyncpg
from datetime import datetime
import pytz
from dotenv import load_dotenv

load_dotenv()

IST = pytz.timezone("Asia/Kolkata")

async def main():
    host = os.getenv("DB_HOST", "db" if os.getenv("DOCKER_ENV") else "localhost")
    port = os.getenv("DB_PORT", "5432")
    database = os.getenv("DB_NAME", "trading_bot")
    user = os.getenv("DB_USER", "ayman")
    password = os.getenv("DB_PASSWORD", "trading_pass")
    
    try:
        conn = await asyncpg.connect(user=user, password=password, database=database, host="localhost", port=int(port))
        
        today = datetime.now(IST).date()
        print(f"Checking status for {today}...")

        # 1. Get Opening Balance
        opening_bal = await conn.fetchval("""
            SELECT total_value FROM portfolio_history 
            WHERE portfolio_type = 'PAPER' AND CAST(time AS DATE) = $1
            ORDER BY time ASC LIMIT 1
        """, today)
        
        if not opening_bal:
            opening_bal = await conn.fetchval("""
                SELECT total_value FROM portfolio_history 
                WHERE portfolio_type = 'PAPER' AND CAST(time AS DATE) < $1
                ORDER BY time DESC LIMIT 1
            """, today)

        # 2. Get Current Balance
        current_equity = await conn.fetchval("""
            SELECT total_value FROM portfolio_history 
            WHERE portfolio_type = 'PAPER'
            ORDER BY time DESC LIMIT 1
        """)

        print(f"\n--- Drawdown Analysis ---")
        print(f"Opening Balance: ₹{float(opening_bal):,.2f}")
        print(f"Current Equity:  ₹{float(current_equity):,.2f}")
        
        if opening_bal and current_equity:
            drawdown = (float(opening_bal) - float(current_equity)) / float(opening_bal)
            print(f"Current Drawdown: {drawdown*100:.2f}%")
            if drawdown >= 0.05:
                print("🚨 CIRCUIT BREAKER THRESHOLD EXCEEDED (>= 5%)")
            else:
                print("✅ Drawdown is within limits.")

        await conn.close()
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
