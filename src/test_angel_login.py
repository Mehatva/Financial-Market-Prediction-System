import os
import pyotp
from dotenv import load_dotenv
from SmartApi import SmartConnect

# Load environment variables from .env file
load_dotenv()

def test_angel_login():
    print("Initializing SmartAPI Client...")
    
    api_key = os.getenv("ANGEL_API_KEY")
    client_code = os.getenv("ANGEL_CLIENT_CODE")
    password = os.getenv("ANGEL_PASSWORD")
    totp_secret = os.getenv("ANGEL_TOTP_SECRET")

    if not all([api_key, client_code, password, totp_secret]):
        print("Error: Missing credentials in .env file.")
        print(f"API Key found: {'Yes' if api_key else 'No'}")
        print(f"Client Code found: {'Yes' if client_code else 'No'}")
        print(f"Password found: {'Yes' if password else 'No'}")
        print(f"TOTP Secret found: {'Yes' if totp_secret else 'No'}")
        return

    # Initialize SmartConnect
    smartApi = SmartConnect(api_key)
    
    # Generate TOTP dynamically
    try:
        print("Generating TOTP...")
        totp = pyotp.TOTP(totp_secret).now()
    except Exception as e:
        print(f"Failed to generate TOTP. Is the secret correct?: {e}")
        return

    # Attempt to login
    try:
        print(f"Attempting login for User: {client_code}...")
        data = smartApi.generateSession(client_code, password, totp)
        
        if data['status']:
            print("Login Successful! 🎉")
            # Get User Profile to verify connection
            print("Fetching Profile Details...")
            profile = smartApi.getProfile(smartApi.access_token)
            
            if 'data' in profile:
                name = profile['data'].get('name', 'Unknown')
                clientId = profile['data'].get('clientcode', client_code)
                print(f"Connected successfully as: {name} (Client ID: {clientId})")
            else:
                print("Connected successfully, but couldn't fetch profile details:", profile)
                
        else:
            print("Login Failed ❌")
            print("Error Details:", data.get('message', 'No error message provided'))
            
    except Exception as e:
        print(f"An exception occurred during login: {e}")

if __name__ == "__main__":
    test_angel_login()
