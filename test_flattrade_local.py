import sys
import os
import hashlib
from dotenv import load_dotenv

load_dotenv()
from src.flattrade_auth import get_flattrade_client

c = get_flattrade_client()
print('Success! Client:', c)
