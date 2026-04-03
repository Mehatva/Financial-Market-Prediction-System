import os
import asyncio
import logging
import httpx
from datetime import datetime
from dotenv import load_dotenv
from src.utils import get_now_ist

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

    async def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        """Sends a message to the configured Telegram chat with HTML fallback."""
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
                
                # If HTML mode fails (status 400), try again in plain text
                if response.status_code != 200:
                    logger.warning(f"Telegram HTML send failed ({response.status_code}). Falling back to plain text.")
                    payload.pop("parse_mode")
                    response = await client.post(self.base_url, json=payload)
                    
                response.raise_for_status()
                return True
        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False

    async def send_trade_alert(self, ticker: str, side: str, price: float, confidence: float, reason: str = None, meta: dict = None):
        """Sends a formatted trade entry/exit alert with clear type tagging."""
        emoji = "🚀" if "BUY" in side or "LONG" in side else "📉"
        if "SELL" in side or "EXIT" in side:
            emoji = "💰"
            
        # Determine Trade Type Label
        tag = "🧪 PAPER"
        if "LIVE" in side: tag = "✅ REAL"
        if "SHADOW" in side: tag = "👻 SHADOW"
        
        msg = (
            f"<b>{tag} TRADE: {side}</b>\n"
            f"--------------------\n"
            f"<b>Stock:</b> <code>{ticker}</code>\n"
            f"<b>Price:</b> Rs.{price:.2f}\n"
            f"<b>Confidence:</b> {confidence*100:.1f}%\n"
        )
        
        if meta:
            msg += f"<b>Indicators:</b>\n"
            if 'RSI_14' in meta: msg += f"• RSI: {meta['RSI_14']:.1f}\n"
            if 'MACD' in meta: msg += f"• MACD: {'POS' if meta['MACD'] > 0 else 'NEG'}\n"
            if 'Sentiment_Proxy' in meta: msg += f"• Sentiment: {meta['Sentiment_Proxy']:.2f}\n"

        if reason:
            msg += f"\n<b>Strategy:</b> <i>{reason}</i>\n"
            
        msg += f"\n🕒 <i>Timestamp: {get_now_ist().strftime('%H:%M:%S')}</i>"
        return await self.send_message(msg)

    async def send_portfolio_summary(self, title: str, cash: float, total_value: float, positions: dict, daily_pnl: float = 0.0):
        """Sends a formatted portfolio snapshot summary with open positions and PnL."""
        pnl_emoji = "🔼" if daily_pnl >= 0 else "🔽"
        
        msg = (
            f"📊 <b>{title}</b>\n"
            f"--------------------\n"
            f"<b>Net Worth:</b> Rs.{total_value:,.2f}\n"
            f"<b>Free Cash:</b> Rs.{cash:,.2f}\n"
            f"<b>Positions:</b> {len(positions)}\n"
            f"<b>Day's PnL:</b> {pnl_emoji} {daily_pnl:+.2f}%\n"
        )

        if positions:
            msg += "\n<b>Active Holdings:</b>\n"
            for ticker, pos in positions.items():
                qty = pos.get('qty', 0)
                entry = pos.get('entry_price', 0.0)
                current = pos.get('ltp', entry) # Use entry if ltp not provided
                pnl_val = (current - entry) * qty
                pnl_perc = (current - entry) / entry * 100 if entry > 0 else 0.0
                
                trend = "🟢" if pnl_val >= 0 else "🔴"
                msg += f"• <code>{ticker}</code>: {qty} @ Rs.{entry:.2f} {trend} ({pnl_perc:+.2f}%)\n"
            
        msg += f"\n📅 <i>{get_now_ist().strftime('%Y-%m-%d %H:%M')}</i>"
        return await self.send_message(msg)

    async def send_daily_report(self, summary: dict):
        """Sends a professional end-of-day summary report."""
        pnl_val = summary.get('total_pnl_val', 0.0)
        pnl_perc = summary.get('total_pnl_perc', 0.0)
        pnl_emoji = "💰" if pnl_perc >= 0 else "📉"
        
        msg = (
            f"🏁 <b>MARKET CLOSED: DAILY PERFORMANCE</b>\n"
            f"--------------------\n"
            f"<b>Trades Today:</b> {summary.get('trades_count', 0)}\n"
            f"<b>Wins/Losses:</b> {summary.get('wins', 0)}W | {summary.get('losses', 0)}L\n"
            f"<b>Net Profit/Loss:</b> Rs.{pnl_val:,.2f}\n"
            f"<b>Total Return:</b> {pnl_emoji} {pnl_perc:+.2f}%\n\n"
            f"<b>Final Net Worth:</b> Rs.{summary.get('net_worth', 0.0):,.2f}\n"
            f"--------------------\n"
            f"<i>Everything is perfectly synced. Bot will resume at market open.</i>\n"
        )
        return await self.send_message(msg)

    async def send_scan_summary(self, signals_found: list, suppress_empty: bool = True):
        """Sends a summary of multiple stock scans. If suppress_empty is True, only sends if signals exist."""
        if not signals_found:
            if suppress_empty:
                return True
            return await self.send_message("🔍 <b>Scan Complete</b>: No strong AI signals detected in this cycle.")
            
        msg = "🎯 <b>AI SCAN SIGNALS DETECTED</b>\n--------------------\n"
        for sig in signals_found:
            msg += f"• <code>{sig['ticker']}</code>: <b>{sig['action']}</b> ({sig['conf']})\n"
            
        msg += f"\n🕒 <i>Scan Time: {get_now_ist().strftime('%H:%M:%S')}</i>"
        msg += "\n<i>Check logs for full reasoning depth.</i>"
        return await self.send_message(msg)

    async def send_error_alert(self, error_type: str, details: str, suggested_action: str = "Check logs"):
        """Sends a prominent error alert with actionable details."""
        msg = (
            f"⚠️ <b>BOT SYSTEM ALERT: {error_type}</b>\n"
            f"--------------------\n"
            f"<b>Details:</b> <i>{details}</i>\n"
            f"<b>Recommended Action:</b> <code>{suggested_action}</code>\n"
            f"--------------------\n"
            f"🕒 <i>Time: {get_now_ist().strftime('%H:%M:%S')}</i>"
        )
        return await self.send_message(msg)

# Singleton instance
telegram_bot = TelegramHandler()
