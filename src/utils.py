import os
import pyotp
import logging
import pytz
from datetime import datetime, time as dt_time, timedelta
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load .env variables
load_dotenv()

from src.flattrade_auth import get_flattrade_client

IST = pytz.timezone("Asia/Kolkata")

def get_now_ist():
    """Returns the current time in IST."""
    return datetime.now(IST)

def get_market_start_time(date_obj=None):
    """
    Returns the 9:15 AM IST datetime for a given date.
    If date_obj is None, uses today.
    """
    if date_obj is None:
        date_obj = get_now_ist()
    return date_obj.replace(hour=9, minute=15, second=0, microsecond=0)

def is_market_holiday(date_obj=None):
    """
    Checks if a given date (default today) is an NSE market holiday (2024-2026).
    """
    if date_obj is None:
        date_obj = get_now_ist()
    
    # Weekends
    if date_obj.weekday() >= 5: 
        return True
    
    # 2024-2026 NSE Holidays
    holidays = [
        "2026-01-26", # Republic Day
        "2026-03-24", # Holi
        "2026-03-30", # Id-ul-Fitr (Estimated)
        "2026-04-14", # Ambedkar Jayanti
        "2026-05-01", # Maharashtra Day
        "2026-08-15", # Independence Day
        "2026-10-02", # Gandhi Jayanti
        "2026-10-21", # Dussehra
        "2026-12-25", # Christmas
    ]
    return date_obj.strftime("%Y-%m-%d") in holidays

def is_market_open() -> bool:
    """Checks if the Indian stock market (NSE) is currently open."""
    now = get_now_ist()
    if is_market_holiday():
        return False
    
    # Market hours: 9:15 AM to 3:30 PM IST
    open_time = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
    
    return open_time <= now <= close_time

def seconds_until_next_open() -> int:
    """Calculates seconds until the next 9:15 AM IST market open."""
    now_et = get_now_ist()
    candidate = now_et
    
    # If it's already after 9:15 AM, start looking from tomorrow
    if now_et.hour > 9 or (now_et.hour == 9 and now_et.minute >= 15):
        candidate += timedelta(days=1)
        
    while True:
        if not is_market_holiday(candidate):
            next_open = candidate.replace(hour=9, minute=15, second=0, microsecond=0)
            if next_open > now_et:
                break
        candidate += timedelta(days=1)
        if (candidate - now_et).days > 10: # Safety break
            break
            
    diff = (next_open - now_et).total_seconds()
    return max(int(diff), 60)

# ─────────────────────────────────────────────────────────────────────────────
# Kotak Neo API Client (Singleton)
# ─────────────────────────────────────────────────────────────────────────────

_kotak_instance = None

def get_kotak_client(force_new=False):
    """
    Initialises and authenticates the Kotak Neo NeoAPI client (Singleton).

    Auth flow:
        1. NeoAPI(consumer_key, environment='prod')
        2. client.totp_login(mobile_number, ucc, totp)
        3. client.totp_validate(mpin)

    Returns the authenticated NeoAPI client, or None on failure.
    Session is re-used until an API call reports it expired, at which
    point callers clear _kotak_instance and call this again.
    """
    global _kotak_instance

    if force_new:
        _kotak_instance = None

    # Re-use existing session if present
    if _kotak_instance is not None:
        return _kotak_instance

    try:
        from neo_api_client import NeoAPI
    except ImportError:
        logger.error("neo-api-client not installed. Run: pip install neo-api-client")
        return None

    consumer_key = os.getenv("KOTAK_CONSUMER_KEY")
    mobile_number = os.getenv("KOTAK_MOBILE_NUMBER")
    ucc           = os.getenv("KOTAK_UCC")
    mpin          = os.getenv("KOTAK_MPIN")
    totp_secret   = os.getenv("KOTAK_TOTP_SECRET")

    if not all([consumer_key, mobile_number, ucc, mpin, totp_secret]):
        logger.error(
            "Missing Kotak credentials. Ensure KOTAK_CONSUMER_KEY, "
            "KOTAK_MOBILE_NUMBER, KOTAK_UCC, KOTAK_MPIN, and "
            "KOTAK_TOTP_SECRET are set in .env"
        )
        return None

    # Kotak tradeApiLogin requires full international format: +91XXXXXXXXXX
    # Do NOT strip the +91 — the API validates format strictly
    mobile = mobile_number.strip()
    if not mobile.startswith("+"):
        mobile = "+" + mobile  # ensure leading +

    try:
        client = NeoAPI(consumer_key=consumer_key, environment="prod")
        logger.info("Kotak NeoAPI instance created.")

        totp = pyotp.TOTP(totp_secret).now()
        login_resp = client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)

        # totp_login does NOT raise on failure — check explicitly
        if isinstance(login_resp, dict) and login_resp.get("error"):
            errs = login_resp["error"]
            logger.error(f"Kotak totp_login rejected: {errs}")
            logger.error(
                "→ Likely cause: expired/invalid KOTAK_CONSUMER_KEY. "
                "Regenerate it at https://developer.kotaksecurities.com"
            )
            _kotak_instance = None
            return None
        logger.info("Kotak TOTP login successful.")

        validate_resp = client.totp_validate(mpin=mpin)

        # totp_validate does NOT raise on failure — check explicitly
        if isinstance(validate_resp, dict) and validate_resp.get("error"):
            errs = validate_resp["error"]
            logger.error(f"Kotak totp_validate rejected: {errs}")
            _kotak_instance = None
            return None
        logger.info(f"Kotak 2FA session established for UCC: {ucc}")

        _kotak_instance = client
        return _kotak_instance

    except Exception as e:
        logger.error(f"Kotak login failed: {e}")
        _kotak_instance = None
        return None

def get_token_info(symbol: str, exchange: str = "NSE") -> str:
    """
    Kotak NeoAPI uses symbol strings (e.g. 'RELIANCE-EQ') directly —
    no numeric instrument tokens are required.

    This stub is kept so that any code that calls get_token_info() still
    works. It simply returns the symbol itself so the caller can treat a
    non-None return as 'ticker is valid'.
    """
    if not symbol:
        return None
    # Return the EQ-suffixed symbol which Kotak uses as trading_symbol
    if exchange == "NSE" and not symbol.endswith("-EQ") and not symbol.endswith("NIFTY"):
        return f"{symbol}-EQ"
    return symbol


if __name__ == "__main__":
    client = get_kotak_client()
    if client:
        print("Kotak client authenticated successfully!")
        try:
            limits = client.limits()
            print(f"Account limits: {limits}")
        except Exception as e:
            print(f"Could not fetch limits: {e}")
