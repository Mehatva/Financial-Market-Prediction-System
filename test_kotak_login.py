import os
import time
from dotenv import load_dotenv
from neo_api_client import NeoAPI
import pyotp

load_dotenv()

def test_kotak_connection():
    print("Testing Kotak Neo API Connection...")
    consumer_key = os.getenv("KOTAK_CONSUMER_KEY")
    mobile_number = os.getenv("KOTAK_MOBILE_NUMBER")
    ucc = os.getenv("KOTAK_UCC")
    mpin = os.getenv("KOTAK_MPIN")
    totp_secret = os.getenv("KOTAK_TOTP_SECRET")
    
    if not all([consumer_key, mobile_number, ucc, mpin, totp_secret]):
        print("ERROR: Missing one or more KOTAK credentials in .env file.")
        return False
        
    try:
        client = NeoAPI(
            consumer_key=consumer_key,
            environment='prod'
        )
        print("[1/3] NeoAPI instance created.")
        
        # Kotak tradeApiLogin requires full international format +91XXXXXXXXXX
        # Keep the +91 — stripping it causes a 400 'Invalid MobileNumber' error
        mobile = mobile_number.strip()
        if not mobile.startswith("+"):
            mobile = "+" + mobile
        
        totp = pyotp.TOTP(totp_secret).now()
        
        login_resp = client.totp_login(mobile_number=mobile, ucc=ucc, totp=totp)
        # totp_login does NOT raise exceptions on failure — check explicitly
        if isinstance(login_resp, dict) and login_resp.get("error"):
            print(f"FAILED at step 2 (totp_login): {login_resp['error']}")
            print("→ Fix: Regenerate KOTAK_CONSUMER_KEY at https://developer.kotaksecurities.com")
            return False
        print("[2/3] TOTP Login successful.")
        
        validate_resp = client.totp_validate(mpin=mpin)
        # totp_validate does NOT raise exceptions on failure — check explicitly
        if isinstance(validate_resp, dict) and validate_resp.get("error"):
            print(f"FAILED at step 3 (totp_validate): {validate_resp['error']}")
            return False
        print("[3/3] 2FA session established successfully!")
        print("API keys are valid!")
        return True
        
    except Exception as e:
        print(f"FAILED TO CONNECT: {str(e)}")
        return False

if __name__ == "__main__":
    test_kotak_connection()
