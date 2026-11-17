import os
import pyotp
import hashlib
import logging
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load .env variables (override stale container environment variables)
load_dotenv(override=True)

_flattrade_instance = None

def get_flattrade_client(force_new=False):
    """
    Initialises and authenticates the Flattrade (NorenApi) client.
    """
    global _flattrade_instance

    if force_new:
        _flattrade_instance = None

    if _flattrade_instance is not None:
        return _flattrade_instance

    try:
        from NorenRestApiPy.NorenApi import NorenApi
    except ImportError:
        logger.error("NorenRestApiPy not installed. Run: pip install NorenRestApiPy")
        return None

    # Flattrade API requires a subclass to handle websockets if needed, but NorenApi is fine for REST.
    class FlattradeApi(NorenApi):
        def __init__(self):
            super().__init__(
                host='https://piconnect.flattrade.in/PiConnectAPI/',
                websocket='wss://piconnect.flattrade.in/PiConnectWSAPI/'
            )

    user_id = os.getenv("FLATTRADE_USER_ID")
    password = os.getenv("FLATTRADE_PASSWORD")
    totp_secret = os.getenv("FLATTRADE_TOTP_SECRET")  # TOTP secret for auto-generating OTP
    api_key = os.getenv("FLATTRADE_API_KEY")
    api_secret = os.getenv("FLATTRADE_API_SECRET")
    
    if not all([user_id, password, totp_secret, api_key, api_secret]):
        logger.error("Missing Flattrade credentials in .env (need FLATTRADE_TOTP_SECRET)")
        return None

    try:
        api = FlattradeApi()
        
        import sys as _sys
        _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from flattrade_playwright_auth import get_flattrade_access_token_headless
        
        # Login to Flattrade via headless browser using auto-generated TOTP
        token = get_flattrade_access_token_headless(user_id, password, totp_secret, api_key, api_secret)
        
        if token:
            api.set_session(userid=user_id, password=password, usertoken=token)
            logger.info("Flattrade login successful via Playwright.")
            _flattrade_instance = api
            return _flattrade_instance
        else:
            logger.error(f"Flattrade headless login failed.")
            return None

    except Exception as e:
        logger.error(f"Flattrade connection exception: {e}")
        return None

if __name__ == "__main__":
    client = get_flattrade_client(force_new=True)
    if client:
        print("Test Flattrade login successful!")
