import os
import json
import requests
import pyotp
import logging
import pytz
from datetime import datetime
from dotenv import load_dotenv
from SmartApi import SmartConnect

import threading

# Setup logging
logger = logging.getLogger(__name__)

# Load .env variables
load_dotenv()

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
TOKEN_FILE = os.path.join(CACHE_DIR, 'OpenAPIScripMaster.json')
TOKEN_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

_SMART_CLIENT = None
_API_LOCK = threading.Lock() 
_TOKEN_CACHE = None # Memory cache for 15MB instrument master
IST = pytz.timezone("Asia/Kolkata")

def get_now_ist():
    """Returns the current time in Indian Standard Time (IST)."""
    return datetime.now(IST)

def get_smartapi_client():
    """Initializes and authenticates the Angel One SmartAPI client (Cached Singleton)."""
    global _SMART_CLIENT
    
    with _API_LOCK:
        # Return cached client if it exists and session is active
        if _SMART_CLIENT:
            try:
                # Optimized check: If we have an active refresh token, try a lightweight profile call
                profile = _SMART_CLIENT.getProfile(_SMART_CLIENT.refresh_token)
                if profile and profile.get('status') is True:
                    return _SMART_CLIENT
            except Exception as e:
                logger.warning(f"Cached SmartAPI session invalid ({e}). Resetting...")
                _SMART_CLIENT = None
        
        # ... logic for new authentication ...
        api_key = os.getenv("ANGEL_API_KEY")
        client_code = os.getenv("ANGEL_CLIENT_ID", os.getenv("ANGEL_CLIENT_CODE"))
        password = os.getenv("ANGEL_PIN", os.getenv("ANGEL_PASSWORD"))
        totp_seed = os.getenv("ANGEL_TOTP_SECRET")

        if not all([api_key, client_code, password, totp_seed]):
            logger.error("🚫 Missing Angel One credentials in .env. Cannot self-heal.")
            return None

        # Create new connection
        smartApi = SmartConnect(api_key=api_key)
        
        try:
            # Generate TOTP dynamically for fresh session
            totp = pyotp.TOTP(totp_seed).now()
            res = smartApi.generateSession(client_code, password, totp)
            
            if res and res.get('status'):
                logger.info(f"✅ Self-Heal: Successfully re-authenticated as {client_code}")
                _SMART_CLIENT = smartApi
                return _SMART_CLIENT
            else:
                err_msg = res.get('message', 'Unknown credentials failure')
                logger.error(f"❌ Autoscale Login Failed: {err_msg}")
                return None
        except Exception as e:
            logger.error(f"💥 Angel One Authentication Exception: {e}")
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
    Example: get_token_info("RELIANCE", "NSE") -> "2885"
    """
    global _TOKEN_CACHE

    try:
        if not _TOKEN_CACHE:
            if not os.path.exists(TOKEN_FILE):
                fetch_instrument_tokens()
            
            with open(TOKEN_FILE, 'r') as f:
                _TOKEN_CACHE = json.load(f)
            logger.info(f"Loaded {len(_TOKEN_CACHE)} instruments into memory cache.")

        # Use EQ suffix for NSE stocks to avoid index confusion
        search_symbol = f"{symbol}-EQ" if (exchange == "NSE" and "-EQ" not in symbol and not symbol.endswith("NIFTY")) else symbol
                
        # First pass: try with search_symbol (e.g. RELIANCE-EQ)
        for item in _TOKEN_CACHE:
            if item.get('exch_seg') == exchange and item.get('symbol') == search_symbol:
                return item.get('token')
                
        # Second pass: Exact match if EQ trick failed (e.g. NSE indices)
        for item in _TOKEN_CACHE:
            if item.get('exch_seg') == exchange and item.get('symbol') == symbol:
                return item.get('token')
        
        # Third pass: Robust fuzzy match (Mastery Hardening)
        # Some symbols might be named slightly differently (e.g. TATAMOTORS vs TATA MOTORS)
        # We look for any symbol that starts with our ticker or is extremely similar.
        clean_symbol = symbol.replace(" ", "").upper()
        for item in _TOKEN_CACHE:
            if item.get('exch_seg') == exchange:
                item_symbol = item.get('symbol', '').replace("-EQ", "").replace(" ", "").upper()
                if item_symbol == clean_symbol:
                    logger.info(f"Fuzzy matched {symbol} to {item.get('symbol')} ({item.get('token')})")
                    return item.get('token')
                    
        logger.warning(f"Could not find token for {symbol} on {exchange}.")
        return None
    except Exception as e:
        logger.error(f"Error fetching token info: {e}")
        return None

def is_market_holiday():
    """Detects NSE holidays. Currently returns False; can be expanded with a holiday list."""
    # Simple check for Sat/Sun
    now = get_now_ist()
    if now.weekday() >= 5: # 5=Sat, 6=Sun
        return True
    return False # Add custom holiday dates here if needed

if __name__ == "__main__":
    # Test script functionalities
    client = get_smartapi_client()
    if client:
        print("Client is active!")
        
    token = get_token_info("RELIANCE", "NSE")
    print(f"Token for RELIANCE is {token}")
