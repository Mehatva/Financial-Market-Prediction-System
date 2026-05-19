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
        self._error_cooldowns = {}  # Cache to deduplicate error alerts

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
        
        is_exit = "SELL" in side or "EXIT" in side
        label = "PnL" if is_exit else "AI Confidence"
        val_str = f"{confidence*100:+.2f}%" if is_exit else f"{confidence*100:.1f}%"
        
        msg = (
            f"{emoji} <b>AI TRADE ALERT: {side}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Stock:</b> <code>{ticker}</code>\n"
            f"<b>Price:</b> ₹{price:.2f}\n"
            f"<b>{label}:</b> {val_str}\n"
        )
        
        if meta:
            # Check if we have ANY indicators in meta
            indicators = []
            if 'RSI_14' in meta: indicators.append(f"• RSI: {meta['RSI_14']:.1f}")
            if 'MACD' in meta: 
                macd_val = meta['MACD']
                macd_label = "BULLISH" if macd_val > 0 else "BEARISH"
                indicators.append(f"• MACD: {macd_label} ({macd_val:+.2f})")
            if 'Sentiment_Proxy' in meta: indicators.append(f"• Sentiment: {meta['Sentiment_Proxy']:+.2f}")
            
            if indicators:
                msg += f"<b>Indicators:</b>\n" + "\n".join(indicators) + "\n"

        if reason:
            msg += f"\n<b>Strategy:</b> <i>{reason}</i>\n"
            
        msg += f"\n🕒 <i>Timestamp: {get_now_ist().strftime('%H:%M:%S')}</i>"
        return await self.send_message(msg)

    async def send_portfolio_summary(self, title: str, cash: float, total_value: float, positions: dict, daily_pnl: float = 0.0):
        """Sends a formatted portfolio snapshot summary with open positions and PnL."""
        pnl_emoji = "🔼" if daily_pnl >= 0 else "🔽"
        
        msg = (
            f"📊 <b>{title}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Net Worth:</b> ₹{total_value:,.2f}\n"
            f"<b>Free Cash:</b> ₹{cash:,.2f}\n"
            f"<b>Positions:</b> {len(positions)}\n"
            f"<b>Day's PnL:</b> {pnl_emoji} {daily_pnl:+.2f}%\n"
        )

        if positions:
            msg += "\n<b>Active Holdings:</b>\n"
            for ticker, pos in positions.items():
                qty = pos.get('qty', 0)
                entry = pos.get('entry_price', 0.0)
                current = pos.get('ltp', entry) # Use entry if ltp not provided
                side = pos.get('type', 'LONG')
                
                if side == 'LONG':
                    pnl_val = (current - entry) * qty
                    pnl_perc = (current - entry) / entry * 100 if entry > 0 else 0.0
                else:
                    pnl_val = (entry - current) * qty
                    pnl_perc = (entry - current) / entry * 100 if entry > 0 else 0.0
                
                trend = "🟢" if pnl_val >= 0 else "🔴"
                msg += f"• <code>{ticker}</code>: {qty} @ ₹{entry:.2f} {trend} ({pnl_perc:+.2f}%)\n"
            
        msg += f"\n📅 <i>{get_now_ist().strftime('%Y-%m-%d %H:%M')}</i>"
        return await self.send_message(msg)

    async def send_daily_report(self, summary: dict, shadow_summary: dict = None):
        """Sends a professional end-of-day summary report including Paper and Shadow tracks."""
        pnl_val = summary.get('total_pnl_val', 0.0)
        pnl_perc = summary.get('total_pnl_perc', 0.0)
        pnl_emoji = "💰" if pnl_perc >= 0 else "📉"
        
        msg = (
            f"🏁 <b>MARKET CLOSED: PERFORMANCE REPORT</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>🧪 PAPER PORTFOLIO</b>\n"
            f"• <b>Daily Return:</b> {pnl_emoji} {pnl_perc:+.2f}%\n"
            f"• <b>Realized P&L:</b> ₹{pnl_val:,.2f}\n"
            f"• <b>Unrealized P&L:</b> ₹{summary.get('unrealized_pnl', 0.0):,.2f}\n"
            f"• <b>Final Net Worth:</b> ₹{summary.get('net_worth', 0.0):,.2f}\n"
            f"• <b>Activity:</b> {summary.get('closed_count', 0)} Trades ({summary.get('wins', 0)}W | {summary.get('losses', 0)}L)\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
        )
        
        if shadow_summary:
            spnl_val = shadow_summary.get('total_pnl_val', 0.0)
            spnl_perc = shadow_summary.get('total_pnl_perc', 0.0)
            spnl_emoji = "💰" if spnl_perc >= 0 else "📉"
            msg += (
                f"<b>👻 SHADOW PORTFOLIO</b>\n"
                f"• <b>Daily Return:</b> {spnl_emoji} {spnl_perc:+.2f}%\n"
                f"• <b>Realized P&L:</b> ₹{spnl_val:,.2f}\n"
                f"• <b>Unrealized P&L:</b> ₹{shadow_summary.get('unrealized_pnl', 0.0):,.2f}\n"
                f"• <b>Final Net Worth:</b> ₹{shadow_summary.get('net_worth', 0.0):,.2f}\n"
                f"• <b>Activity:</b> {shadow_summary.get('closed_count', 0)} Trades ({shadow_summary.get('wins', 0)}W | {shadow_summary.get('losses', 0)}L)\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
            )
            
        msg += f"<i>Stats are based on closed positions today. Bot will resume at next market open.</i>\n"
        return await self.send_message(msg)

    async def send_scan_summary(self, signals_found: list, suppress_empty: bool = True):
        """Sends a summary of multiple stock scans. If suppress_empty is True, only sends if signals exist."""
        if not signals_found:
            if suppress_empty:
                return True
            return await self.send_message("🔍 <b>Scan Complete</b>: No strong AI signals detected in this cycle.")
            
        msg = "🎯 <b>AI SCAN SIGNALS DETECTED</b>\n━━━━━━━━━━━━━━━━━━━━\n"
        for sig in signals_found:
            msg += f"• <code>{sig['ticker']}</code>: <b>{sig['action']}</b> ({sig['conf']})\n"
            
        msg += f"\n🕒 <i>Scan Time: {get_now_ist().strftime('%H:%M:%S')}</i>"
        msg += "\n<i>Check logs for full reasoning depth.</i>"
        return await self.send_message(msg)

    async def send_hourly_summary(self, paper_equity: float, shadow_equity: float, daily_trades: list, current_prices: dict, paper_return_perc: float = 0.0, shadow_return_perc: float = 0.0):
        """Sends a high-level hourly progress update with segmented performance tables."""
        paper_trades = [t for t in daily_trades if t['portfolio_type'] == 'PAPER']
        shadow_trades = [t for t in daily_trades if t['portfolio_type'] == 'SHADOW']
        
        # Calculate daily invested
        paper_invested = sum([t['qty'] * t['entry_price'] for t in paper_trades if t['status'] == 'OPEN'])
        shadow_invested = sum([t['qty'] * t['entry_price'] for t in shadow_trades if t['status'] == 'OPEN'])
        
        # Win Rate
        total_closed = [t for t in daily_trades if t['status'] == 'CLOSED']
        wins = [t for t in total_closed if (t['pnl_perc'] or 0) > 0]
        win_rate = (len(wins) / len(total_closed) * 100) if total_closed else 0
        
        paper_trend = "🔼" if paper_return_perc >= 0 else "🔽"
        shadow_trend = "🔼" if shadow_return_perc >= 0 else "🔽"
        
        msg = (
            f"🕚 <b>HOURLY SYSTEM UPDATE</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💰 <b>PORTFOLIO HEALTH</b>\n"
            f"• <b>Paper Net Worth:</b> ₹{paper_equity:,.2f} ({paper_trend} {paper_return_perc:+.2f}%)\n"
            f"• <b>Shadow Net Worth:</b> ₹{shadow_equity:,.2f} ({shadow_trend} {shadow_return_perc:+.2f}%)\n"
            f"• <b>Total Invested Today:</b> ₹{paper_invested + shadow_invested:,.2f}\n"
            f"• <b>Today's Win Rate:</b> {win_rate:.1f}%\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
        )
        
        # Segmented Tables
        for label, trades in [("🧪 PAPER TRADES", paper_trades), ("👻 SHADOW TRADES", shadow_trades)]:
            if not trades: continue
            msg += f"<b>{label}</b>\n"
            for t in trades:
                stock = t['symbol']
                side = t['type']
                entry = t['entry_price']
                status = t['status']
                ltp = current_prices.get(stock, entry)
                
                if status == 'OPEN':
                    if side == 'LONG':
                        pnl = (ltp - entry) / entry * 100 if entry > 0 else 0
                    else:
                        pnl = (entry - ltp) / entry * 100 if entry > 0 else 0
                        
                    trend = "🟢" if pnl >= 0 else "🔴"
                    msg += f"• <code>{stock}</code>: {side} @ {entry:.1f} → {ltp:.1f} {trend} ({pnl:+.2f}%)\n"
                    
                    # AT RISK MONITOR (within 0.25% of SL)
                    sl = t.get('stop_loss')
                    if sl and ltp > 0:
                        dist_to_sl = abs(ltp - sl) / ltp * 100
                        if dist_to_sl < 0.25:
                            msg += f"   ⚠️ <b>AT RISK: Close to Stop Loss!</b>\n"
                else:
                    exit_p = t.get('exit_price', 0)
                    pnl = t.get('pnl_perc', 0) * 100
                    trend = "✅" if pnl >= 0 else "❌"
                    msg += f"• <code>{stock}</code>: {side} (CLOSED @ ₹{exit_p:.1f}) {trend} ({pnl:+.2f}%)\n"
            msg += "\n"

        msg += f"🕒 <i>Next update in 60 minutes.</i>"
        return await self.send_message(msg)

    async def send_error_alert(self, error_type: str, details: str, suggested_action: str = "Check logs", cooldown_seconds: int = 3600):
        """Sends a prominent error alert with actionable details and cooldown logic."""
        now = datetime.now()
        
        # Deduplication logic to prevent spam
        last_sent = self._error_cooldowns.get(error_type)
        if last_sent and (now - last_sent).total_seconds() < cooldown_seconds:
            logger.info(f"Muting repetitive error alert: {error_type}")
            return True
            
        msg = (
            f"⚠️ <b>BOT SYSTEM ALERT: {error_type}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Details:</b> <i>{details}</i>\n"
            f"<b>Recommended Action:</b> <code>{suggested_action}</code>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🕒 <i>Time: {get_now_ist().strftime('%H:%M:%S')}</i>"
        )
        
        success = await self.send_message(msg)
        if success:
            self._error_cooldowns[error_type] = now
            
        return success

# Singleton instance
telegram_bot = TelegramHandler()
