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
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load .env variables
load_dotenv()

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
TOKEN_FILE = os.path.join(CACHE_DIR, 'OpenAPIScripMaster.json')
TOKEN_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

_SMART_CLIENT = None
_API_LOCK = threading.Lock() # Lock for sequential REST calls to avoid rate limits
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
                # Simple check to see if session is alive
                profile = _SMART_CLIENT.getProfile(_SMART_CLIENT.get_refresh_token())
                if profile.get('status'):
                    return _SMART_CLIENT
            except:
                logger.debug("Cached SmartAPI session expired. Re-authenticating...")
                _SMART_CLIENT = None

        api_key = os.getenv("ANGEL_API_KEY")
        client_code = os.getenv("ANGEL_CLIENT_CODE", os.getenv("ANGEL_CLIENT_ID"))
        password = os.getenv("ANGEL_PASSWORD", os.getenv("ANGEL_PIN"))
        totp_secret = os.getenv("ANGEL_TOTP_SECRET")

        if not all([api_key, client_code, password, totp_secret]):
            logger.error("Missing Angel One credentials in .env file.")
            return None

        smartApi = SmartConnect(api_key=api_key)
        
        try:
            totp = pyotp.TOTP(totp_secret).now()
            data = smartApi.generateSession(client_code, password, totp)
            if data['status']:
                logger.info(f"Authenticated with Angel One successfully as {client_code}.")
                _SMART_CLIENT = smartApi
                return _SMART_CLIENT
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
    Example: get_token_info("RELIANCE", "NSE") -> "2885"
    """
    # Most NSE equity symbols end in -EQ in Angel One's master list
    if exchange == "NSE" and "-EQ" not in symbol and not symbol.endswith("NIFTY"):
        search_symbol = f"{symbol}-EQ"
    else:
        search_symbol = symbol

    if not os.path.exists(TOKEN_FILE):
        fetch_instrument_tokens()

    try:
        with open(TOKEN_FILE, 'r') as f:
            tokens = json.load(f)
            
        # First pass: try with EQ suffix
        for item in tokens:
            if item.get('exch_seg') == exchange and item.get('symbol') == search_symbol:
                return item.get('token')
                
        # Second pass: Exact match if EQ trick failed
        for item in tokens:
            if item.get('exch_seg') == exchange and item.get('symbol') == symbol:
                return item.get('token')
                
        logger.warning(f"Could not find token for {symbol} on {exchange}.")
        return None
    except Exception as e:
        logger.error(f"Error reading token file: {e}")
        return None

if __name__ == "__main__":
    # Test script functionalities
    client = get_smartapi_client()
    if client:
        print("Client is active!")
        
    token = get_token_info("RELIANCE", "NSE")
    print(f"Token for RELIANCE is {token}")
