# Financial Market Prediction System (QuantCore)

A **chartless, real-time AI stock prediction and autonomous execution engine** built for the **Indian Equity Market (NSE / Nifty 50 & Nifty 500)**. Instead of requiring traders to manually inspect candlesticks or technical indicators, the system automatically ingests live multi-timeframe market feeds across **`5m`**, **`15m`**, **`1h`**, and **`1d`** charts, extracts institutional price-action and order-flow features, and outputs clear **`BUY` / `SELL` + Confidence %** signals—optionally executing directly via **Flattrade**, **Kotak Neo**, or **Angel One** on AWS EC2.

---

## Architecture

```mermaid
flowchart LR
    A["Live NSE Market Feeds<br/>(TradingView · Broker WS · Fallback)"] --> B["Multi-Timeframe Pipeline<br/>(5m · 15m · 1h · 1d)"]
    B --> C["Chartless Feature Engine<br/>(8 Candle Patterns · VWAP · OBV · ATR · ADX · India VIX · Nifty RS)"]
    C --> D["Adaptive 4-Model Ensemble<br/>(RF · Gradient Boosting · Logistic · Candle GBM + LSTM/CNN)"]
    D --> E["Multi-TF CLI Scanner & FastAPI UI<br/>(Direct BUY / SELL Consensus)"]
    D --> F["Autonomous Risk & Execution Engine<br/>(Dynamic ATR Targets · Expense Lock · TimescaleDB · Telegram)"]
```

---

## Key Capabilities

* **Chartless Multi-Timeframe Prediction (`5m` · `15m` · `1h` · `1d`):** Evaluates micro-scalp (`5m`), intraday (`15m`), swing (`1h`), and positional (`1d`) horizons side by side without manual chart reading.
* **Automated Candlestick & Order-Flow Synthesis:** Computes 8 rule-based candlestick patterns (`Doji`, `Hammer`, `Shooting Star`, `Bullish/Bearish Engulfing`, `Morning/Evening Star`, `Spinning Top`), **VWAP Z-Score**, **OBV Slope**, **ADX / Choppiness Regime Filters**, **India VIX**, and **Relative Strength vs. Nifty 50**.
* **Triple-Barrier Labeling & Adaptive Ensemble:** Trains models on forward profit-target vs. stop-loss barriers (`is_live=False` during training to prevent look-ahead leakage) and weights ensemble voters dynamically from TimescaleDB accuracy history.
* **Live Indian Broker & Cloud Production Stack:**
  * Automated headless TOTP authentication & live order routing (`MIS` intraday & `CNC` swing) for **Flattrade (`PiConnect`)**, **Kotak Neo**, and **Angel One (`SmartAPI`)**.
  * Exact Indian statutory fee model (STT, NSE turnover, SEBI fees, Stamp Duty, GST, CDSL DP charges), dynamic ATR targets, **expense breakeven locking**, **two-tier profit ratchet**, and pre-RMS EOD square-off.
  * Containerized deployment with **Docker**, **TimescaleDB**, and **Telegram** alerts (`docker-compose_prod.yml`).

---

## Repository Structure

* [`cli_dashboard.py`](cli_dashboard.py) — Chartless multi-timeframe (`5m`, `15m`, `1h`, `1d`) live matrix scanner and single-ticker terminal dashboard.
* [`aws_live_trader.py`](aws_live_trader.py) — 24/7 production trading daemon with Flattrade/Kotak execution, TimescaleDB persistence, and adaptive risk management.
* [`api/server.py`](api/server.py) — FastAPI backend & web UI serving live predictions and model consensus.
* [`src/data_fetcher.py`](src/data_fetcher.py) — Live NSE multi-timeframe ingestion (`5m`, `15m`, `1h`, `1d`) with `NSE:NIFTY` and `NSE:INDIAVIX` context caching.
* [`src/feature_engineering.py`](src/feature_engineering.py) — Timeframe-scaled technical, order-flow, volatility, and Triple-Barrier feature pipeline.
* [`src/models.py`](src/models.py) — `MarketPredictor` ensemble (`Random Forest`, `Gradient Boosting`, `Logistic Regression`, `Candle Pattern GBM`, `LSTM`, `1D-CNN`).
* [`src/analysis/charges.py`](src/analysis/charges.py) — Indian equity intraday/delivery statutory fee & tax calculator.

---

## Quick Start

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Chartless Live Multi-Timeframe Matrix (`5m | 15m | 1h | 1d`)
Run the live scanner across NSE stocks without opening a single chart:
```bash
python cli_dashboard.py --multi --tickers RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,SBIN,M&M,BEL
```

### 3. Single-Stock Model Matrix Breakdown
Inspect individual model votes (`Random Forest`, `Gradient Boosting`, `Logistic Regression`, `Candle Pattern GBM`) on any timeframe:
```bash
python cli_dashboard.py --ticker RELIANCE --interval 15m
```

### 4. Web Dashboard (FastAPI)
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### 5. AWS Production Deployment (Docker + TimescaleDB)
Configure `.env` from `.env.template` with your broker and database credentials, then launch:
```bash
docker compose -f docker-compose_prod.yml up -d
```
