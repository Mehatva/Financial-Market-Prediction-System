import os
import asyncio
import logging
import httpx
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class TelegramHandler:
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.enabled = bool(self.bot_token and self.chat_id)
        
        if not self.enabled:
            logger.warning("Telegram Bot Token or Chat ID not found in .env. Alerts will be disabled.")
        
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

    async def send_message(self, text: str, parse_mode: str = "Markdown") -> bool:
        """Sends a message to the configured Telegram chat."""
        if not self.enabled:
            return False
            
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                payload = {
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": parse_mode
                }
                response = await client.post(self.base_url, json=payload)
                response.raise_for_status()
                return True
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False

    async def send_trade_alert(self, ticker: str, action: str, price: float, confidence: float, reason: str = None):
        """Sends a formatted trade entry/exit alert."""
        emoji = "🚀" if action == "BUY" or action == "LONG" else "📉"
        if "SELL" in action or "EXIT" in action:
            emoji = "💰"
            
        msg = (
            f"{emoji} *AI TRADE ALERT: {action}*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"*Stock:* `{ticker}`\n"
            f"*Price:* ₹{price:.2f}\n"
            f"*Confidence:* {confidence*100:.1f}%\n"
        )
        if reason:
            msg += f"*Reason:* {reason}\n"
            
        msg += f"\n_Timestamp: {datetime.now().strftime('%H:%M:%S')}_"
        return await self.send_message(msg)

    async def send_portfolio_summary(self, title: str, cash: float, total_value: float, active_pos: int, daily_pnl: float = 0.0):
        """Sends a formatted portfolio snapshot summary."""
        pnl_emoji = "📈" if daily_pnl >= 0 else "📉"
        
        msg = (
            f"📊 *{title}*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"*Total Value:* ₹{total_value:,.2f}\n"
            f"*Cash:* ₹{cash:,.2f}\n"
            f"*Active Positions:* {active_pos}\n"
            f"{pnl_emoji} *Daily P&L:* {daily_pnl:+.2f}%\n"
            f"\n_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}_"
        )
        return await self.send_message(msg)

# Singleton instance
telegram_bot = TelegramHandler()
