import os
import json
import requests
import pyotp
import logging
import pytz
from datetime import datetime, time as dt_time, timedelta
from dotenv import load_dotenv
from SmartApi import SmartConnect

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load .env variables
load_dotenv()

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
TOKEN_FILE = os.path.join(CACHE_DIR, 'OpenAPIScripMaster.json')
TOKEN_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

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

_smartapi_instance = None
_token_cache = None

def get_smartapi_client():
    """Initializes and authenticates the Angel One SmartAPI client (Singleton)."""
    global _smartapi_instance
    
    # Check if instance exists and is likely still active
    if _smartapi_instance is not None:
        try:
            # Quick check to see if we can still fetch a minor endpoint
            res = _smartapi_instance.rmsLimit()
            if res.get('status'):
                return _smartapi_instance
            else:
                logger.info(f"Angel One session invalid ({res.get('message', 'Expired')}). Re-authenticating...")
                _smartapi_instance = None
        except Exception as e:
            logger.info(f"Cached Angel One session check failed: {e}. Re-authenticating...")
            _smartapi_instance = None

    api_key = os.getenv("ANGEL_API_KEY")
    client_code = os.getenv("ANGEL_CLIENT_CODE", os.getenv("ANGEL_CLIENT_ID"))
    password = os.getenv("ANGEL_PASSWORD", os.getenv("ANGEL_PIN"))
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    if not all([api_key, client_code, password, totp_secret]):
        logger.error("Missing Angel One credentials in .env file.")
        return None

    # Initialize SmartConnect
    smartApi = SmartConnect(api_key=api_key)
    
    try:
        # Generate TOTP dynamically
        totp = pyotp.TOTP(totp_secret).now()
    except Exception as e:
        logger.error(f"Failed to generate TOTP: {e}")
        return None

    # Attempt to login
    try:
        # Pre-set IP to bypass the library's internal (and slow) IP detection
        smartApi.clientPublicIP = "106.193.147.210" 
        data = smartApi.generateSession(client_code, password, totp)
        if data['status']:
            logger.info(f"Authenticated with Angel One successfully as {client_code}.")
            _smartapi_instance = smartApi
            return _smartapi_instance
        else:
            logger.error(f"Login Failed: {data.get('message', 'Unknown Error')}")
            return None
    except Exception as e:
        logger.error(f"Angel One Login Exception: {e}")
        return None

def fetch_instrument_tokens():
    """Downloads the latest instrument token list from Angel One."""
    logger.info("Downloading Angel One Instrument Master (approx 15MB)...")
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        response = requests.get(TOKEN_URL, timeout=30)
        response.raise_for_status()
        with open(TOKEN_FILE, 'w') as f:
            f.write(response.text)
        logger.info("Instrument Master saved successfully.")
    except Exception as e:
        logger.error(f"Failed to download Instrument Master: {e}")

def get_token_info(symbol: str, exchange: str = "NSE") -> str:
    """
    Returns the token string for a given symbol and exchange.
    Uses a global cache to avoid repeated 15MB file reads.
    """
    global _token_cache
    
    # Most NSE equity symbols end in -EQ in Angel One's master list
    if exchange == "NSE" and "-EQ" not in symbol and not symbol.endswith("NIFTY"):
        search_symbol = f"{symbol}-EQ"
    else:
        search_symbol = symbol

    if _token_cache is None:
        if not os.path.exists(TOKEN_FILE):
            fetch_instrument_tokens()
        
        try:
            with open(TOKEN_FILE, 'r') as f:
                _token_cache = json.load(f)
        except Exception as e:
            logger.error(f"Error reading token file: {e}")
            return None

    # Search in cache
    try:
        # First pass: try with EQ suffix or exact search_symbol
        for item in _token_cache:
            if item.get('exch_seg') == exchange and item.get('symbol') == search_symbol:
                return item.get('token')
                
        # Second pass: Exact match if EQ trick failed
        for item in _token_cache:
            if item.get('exch_seg') == exchange and item.get('symbol') == symbol:
                return item.get('token')
                
        return None
    except Exception as e:
        logger.error(f"Error searching token cache: {e}")
        return None

if __name__ == "__main__":
    # Test script functionalities
    client = get_smartapi_client()
    if client:
        print("Client is active!")
        
    token = get_token_info("RELIANCE", "NSE")
    print(f"Token for RELIANCE is {token}")
