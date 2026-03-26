-- Enable TimescaleDB extension (already included in image but good practice)
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- 1. Tickers Table
CREATE TABLE IF NOT EXISTS tickers (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) UNIQUE NOT NULL,
    token VARCHAR(20),
    exchange VARCHAR(10) DEFAULT 'NSE',
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Signals Table (Time-Series)
CREATE TABLE IF NOT EXISTS signals (
    time TIMESTAMP WITH TIME ZONE NOT NULL,
    ticker_id INTEGER REFERENCES tickers(id),
    prediction INTEGER, -- 0: DOWN, 1: UP
    confidence DOUBLE PRECISION,
    voter_split VARCHAR(50),
    metadata JSONB,
    PRIMARY KEY (time, ticker_id)
);
SELECT create_hypertable('signals', 'time', if_not_exists => TRUE);

-- 3. Trades Table
CREATE TABLE IF NOT EXISTS trades (
    id SERIAL PRIMARY KEY,
    ticker_id INTEGER REFERENCES tickers(id),
    type VARCHAR(10), -- 'LONG' or 'SHORT'
    status VARCHAR(20), -- 'OPEN', 'CLOSED', 'CANCELLED'
    portfolio_type VARCHAR(20) DEFAULT 'PAPER', -- 'PAPER', 'SHADOW', 'LIVE'
    entry_price DOUBLE PRECISION,
    exit_price DOUBLE PRECISION,
    qty INTEGER,
    entry_time TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    exit_time TIMESTAMP WITH TIME ZONE,
    stop_loss DOUBLE PRECISION,
    take_profit DOUBLE PRECISION,
    pnl_perc DOUBLE PRECISION,
    external_order_id VARCHAR(50)
);

-- 4. Portfolio Snapshots (Time-Series)
CREATE TABLE IF NOT EXISTS portfolio_history (
    time TIMESTAMP WITH TIME ZONE NOT NULL,
    portfolio_type VARCHAR(20) DEFAULT 'PAPER',
    total_value DOUBLE PRECISION,
    available_cash DOUBLE PRECISION,
    unrealized_pnl DOUBLE PRECISION,
    PRIMARY KEY (time, portfolio_type)
);
SELECT create_hypertable('portfolio_history', 'time', if_not_exists => TRUE);

-- Insert Curated Watchlist
INSERT INTO tickers (symbol, token) VALUES 
('RELIANCE', '2885'),
('HDFCBANK', '1333'),
('ICICIBANK', '512'),
('TCS', '11536'),
('INFY', '1594'),
('SBIN', '3045'),
('BAJFINANCE', '317'),
('ADANIENT', '25'),
('TATAMOTORS', '3456'),
('TATASTEEL', '3499'),
('BHARTIARTL', '10604'),
('KOTAKBANK', '1922'),
('AXISBANK', '5900'),
('LT', '11483'),
('HCLTECH', '7229')
ON CONFLICT (symbol) DO NOTHING;
