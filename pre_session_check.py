"""
Pre-Session Diagnostic Script
Checks: Kotak Auth → Account Limits → Positions → Live Quote → DB connectivity
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv()

import pyotp

def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print('='*55)

# ── 1. Kotak Auth ────────────────────────────────────────
section("1. Kotak Neo Authentication")
try:
    from neo_api_client import NeoAPI
    consumer_key  = os.getenv("KOTAK_CONSUMER_KEY")
    mobile        = os.getenv("KOTAK_MOBILE_NUMBER", "").replace("+91","").replace("+","").strip()
    ucc           = os.getenv("KOTAK_UCC")
    mpin          = os.getenv("KOTAK_MPIN")
    totp_secret   = os.getenv("KOTAK_TOTP_SECRET")

    client = NeoAPI(consumer_key=consumer_key, environment="prod")
    totp   = pyotp.TOTP(totp_secret).now()
    client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
    client.totp_validate(mpin=mpin)
    print(f"  ✅ Authenticated as UCC: {ucc}")
except Exception as e:
    print(f"  ❌ Auth FAILED: {e}")
    sys.exit(1)

# ── 2. Account Limits ────────────────────────────────────
section("2. Account Limits (Available Margin)")
try:
    rms = client.limits()
    print(f"  Raw response: {rms}")
    data = {}
    if isinstance(rms, dict):
        # Kotak sometimes wraps under 'data', sometimes returns flat
        data = rms.get("data", rms)
    if isinstance(data, dict) and "Error Message" not in data:
        net = data.get("Net", data.get("net", data.get("cash", "N/A")))
        utilized = data.get("utilisedAmount", data.get("utiliseddebits", "N/A"))
        print(f"  ✅ Net Available : ₹{net}")
        print(f"     Utilised      : ₹{utilized}")
    else:
        # Market is closed — this is normal outside 9:15–15:30 IST
        err = data.get("Error Message", str(data)) if isinstance(data, dict) else str(data)
        print(f"  ⚠️  Margin data unavailable (market closed or session quirk): {err}")
        print(f"      → This is NORMAL outside market hours. Will work at 9:15 AM.")
except Exception as e:
    print(f"  ❌ limits() FAILED: {e}")

# ── 3. Open Positions ────────────────────────────────────
section("3. Open Positions (Broker Side)")
try:
    pos = client.positions()
    print(f"  Raw response: {pos}")
    pos_data = []
    if isinstance(pos, dict):
        inner = pos.get("data", pos)
        if isinstance(inner, list):
            pos_data = inner
        elif "Error Message" in pos:
            print(f"  ⚠️  Positions unavailable outside market hours (normal): {pos.get('Error Message')}")
    elif isinstance(pos, list):
        pos_data = pos

    if not pos_data:
        print("  ✅ No open positions (clean slate for tomorrow)")
    else:
        for p in pos_data:
            sym = p.get("tsym", p.get("symbolname", "?"))
            qty = p.get("netqty", "?")
            ltp = p.get("ltp", "?")
            print(f"  ⚠️  Open: {sym}  qty={qty}  ltp={ltp}")
except Exception as e:
    print(f"  ❌ positions() FAILED: {e}")

# ── 4. Live Quote ────────────────────────────────────────
section("4. Live Quote (RELIANCE via search_scrip)")
try:
    # Use search_scrip which works outside market hours; quotes() needs live market
    result = client.search_scrip(exchange_segment="nse_cm", symbol="RELIANCE")
    print(f"  Raw: {str(result)[:200]}")
    if result:
        print("  ✅ search_scrip (symbol lookup) working")
    else:
        print("  ⚠️  Empty response from search_scrip")
except Exception as e:
    print(f"  ❌ search_scrip FAILED: {e}")

# ── 4b. Order Report ─────────────────────────────────────
section("4b. Order Report")
try:
    orders = client.order_report()
    print(f"  Raw response keys: {list(orders.keys()) if isinstance(orders, dict) else type(orders)}")
    order_data = orders.get("data", []) if isinstance(orders, dict) else []
    if isinstance(order_data, list):
        print(f"  ✅ Order report accessible — {len(order_data)} orders today")
    else:
        print(f"  ⚠️  Unexpected format: {order_data}")
except Exception as e:
    print(f"  ❌ order_report() FAILED: {e}")


# ── 5. yfinance price feed ───────────────────────────────
section("5. yfinance Fallback Price Feed")
try:
    import yfinance as yf
    ticker = yf.Ticker("RELIANCE.NS")
    hist = ticker.history(period="1d", interval="1m")
    if not hist.empty:
        ltp = round(float(hist["Close"].iloc[-1]), 2)
        print(f"  ✅ RELIANCE last price via yfinance: ₹{ltp}")
    else:
        print("  ⚠️  yfinance returned empty data (market may be closed)")
except Exception as e:
    print(f"  ❌ yfinance FAILED: {e}")

# ── 6. Database (PostgreSQL) ─────────────────────────────
section("6. Database Connectivity (PostgreSQL)")
try:
    import asyncpg, asyncio
    db_url = os.getenv("DATABASE_URL", f"postgresql://{os.getenv('DB_USER','ayman')}:{os.getenv('DB_PASSWORD','trading_pass')}@{os.getenv('DB_HOST','localhost')}:{os.getenv('DB_PORT','5432')}/{os.getenv('DB_NAME','trading_bot')}")

    async def check_db():
        conn = await asyncpg.connect(db_url, timeout=5)
        result = await conn.fetchval("SELECT COUNT(*) FROM trades")
        await conn.close()
        return result

    count = asyncio.run(check_db())
    print(f"  ✅ DB connected — {count} trade records found")
except Exception as e:
    print(f"  ⚠️  DB not reachable locally (expected if running on AWS): {e}")

# ── Summary ──────────────────────────────────────────────
section("SUMMARY")
print("  Run complete. Review any ❌ or ⚠️ above before market open.")
print(f"  Market opens at 09:15 IST tomorrow.")
