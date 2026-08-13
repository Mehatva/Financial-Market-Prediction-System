import os
import sys
from dotenv import load_dotenv
from SmartApi import SmartConnect
import pyotp
import json

load_dotenv()
api_key = os.getenv("ANGEL_API_KEY")
client_code = os.getenv("ANGEL_CLIENT_CODE")
password = os.getenv("ANGEL_PASSWORD")
totp_secret = os.getenv("ANGEL_TOTP_SECRET")

totp = pyotp.TOTP(totp_secret).now()
smartApi = SmartConnect(api_key=api_key)
data = smartApi.generateSession(client_code, password, totp)
if data['status'] == False:
    print("Login Failed")
    sys.exit(1)

positions = smartApi.position()
print(json.dumps(positions.get("data", []), indent=2))
