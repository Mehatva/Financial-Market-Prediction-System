import os
import sys
import logging
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_fetcher import fetch_stock_data, fetch_news_sentiment
from feature_engineering import add_features
from models import MarketPredictor

# Keep CLI output focused on the prediction tables
logging.getLogger().setLevel(logging.ERROR)

console = Console()

INTERVAL_TO_TF = {
    "5m": ("5m", "59d"),
    "15m": ("15m", "59d"),
    "1h": ("hourly", "730d"),
    "1d": ("daily", "730d"),
}


def _load_or_train_predictor(ticker: str, df_raw, tf: str) -> MarketPredictor:
    """Trains an interval-calibrated predictor if enough data exists, else loads cached ticker/global models."""
    predictor = MarketPredictor(params={"ticker": ticker, "skip_dl": True})
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ticker_dir = os.path.join(base_dir, "models", "live_trader", ticker)
    global_dir = os.path.join(base_dir, "src", "saved_models")

    try:
        df_train = add_features(df_raw, current_sentiment=0.0, move_threshold=0.0, timeframe=tf, is_live=False)
        if len(df_train) >= 60 and df_train["Target"].nunique() >= 2:
            predictor.train_models(df_train)
            return predictor
    except Exception:
        pass

    for model_path in (ticker_dir, global_dir):
        if os.path.exists(os.path.join(model_path, "scaler.pkl")):
            predictor.load_models(model_path)
            return predictor

    raise RuntimeError(f"Unable to train or load saved models for {ticker} ({tf}).")


def _predict_for_timeframe(ticker: str, interval: str) -> dict:
    """Computes chartless Ensemble prediction for a single NSE ticker and timeframe."""
    tf, period = INTERVAL_TO_TF.get(interval, ("hourly", "730d"))
    df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
    if df is None or df.empty:
        return {"error": "No data"}

    sentiment = fetch_news_sentiment(ticker)
    df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.0, timeframe=tf, is_live=True)
    if df_features.empty:
        return {"error": "Insufficient bars"}

    predictor = _load_or_train_predictor(ticker, df, tf)
    results = predictor.infer_live(df_features.tail(1))
    ens = results.get("Ensemble Voter", {})
    pred = int(ens.get("prediction", 0))
    conf = float(ens.get("confidence", 0.0))

    return {
        "prediction": pred,
        "confidence": conf,
        "is_confident": bool(ens.get("is_confident", False)),
        "vote_split": ens.get("vote_split", "N/A"),
        "last_price": float(df["Close"].iloc[-1]),
        "results": results,
        "df": df,
        "df_features": df_features,
        "sentiment": sentiment,
    }


def run_multi_timeframe_scanner(tickers: list, intervals=("5m", "15m", "1h", "1d")):
    """Displays a chartless multi-timeframe live NSE prediction matrix (5m, 15m, 1h, 1d)."""
    console.clear()
    console.print(
        Panel(
            "[bold orange3]QUANT[/bold orange3][bold white]CORE[/bold white] | "
            "[bold cyan]Chartless Live NSE Multi-Timeframe Predictor (5m · 15m · 1h · 1d)[/bold cyan]\n"
            "[dim]Synthesizing 8 candlestick patterns + 25+ order-flow, volatility & Nifty 50 RS indicators automatically—no chart inspection needed.[/dim]",
            border_style="orange3",
        )
    )

    matrix = Table(
        title="Live NSE Multi-Timeframe Prediction Matrix",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    matrix.add_column("NSE Stock", style="bold white")
    matrix.add_column("Live Price", justify="right")
    for iv in intervals:
        matrix.add_column(f"{iv} Signal", justify="center")
    matrix.add_column("Multi-TF Consensus", justify="center")

    with console.status("[cyan]Scanning live NSE feeds across 5m, 15m, 1h, and 1d...[/cyan]", spinner="dots"):
        for raw_ticker in tickers:
            ticker = raw_ticker.strip().upper().replace(".NS", "")
            tf_outputs = {}
            latest_price = None

            for iv in intervals:
                try:
                    out = _predict_for_timeframe(ticker, iv)
                    tf_outputs[iv] = out
                    if latest_price is None and "last_price" in out:
                        latest_price = out["last_price"]
                except Exception as exc:
                    tf_outputs[iv] = {"error": str(exc)[:18]}

            price_str = f"₹{latest_price:,.2f}" if latest_price else "-"
            cells = []
            buy_votes = 0
            valid_tfs = 0
            conf_sum = 0.0

            for iv in intervals:
                out = tf_outputs.get(iv, {})
                if "prediction" not in out:
                    cells.append(f"[dim]{out.get('error', 'N/A')}[/dim]")
                    continue
                valid_tfs += 1
                conf_pct = out["confidence"] * 100
                conf_sum += conf_pct
                if out["prediction"] == 1:
                    buy_votes += 1
                    cells.append(f"[bold green]BUY ▲ {conf_pct:.0f}%[/bold green]")
                else:
                    cells.append(f"[bold red]SELL ▼ {conf_pct:.0f}%[/bold red]")

            if valid_tfs == 0:
                consensus = "[dim]UNAVAILABLE[/dim]"
            else:
                avg_conf = conf_sum / valid_tfs
                sell_votes = valid_tfs - buy_votes
                if buy_votes == valid_tfs:
                    consensus = f"[bold green]STRONG BUY ({buy_votes}/{valid_tfs}) · {avg_conf:.0f}%[/bold green]"
                elif buy_votes > sell_votes:
                    consensus = f"[green]BULLISH ({buy_votes}/{valid_tfs}) · {avg_conf:.0f}%[/green]"
                elif sell_votes == valid_tfs:
                    consensus = f"[bold red]STRONG SELL ({sell_votes}/{valid_tfs}) · {avg_conf:.0f}%[/bold red]"
                elif sell_votes > buy_votes:
                    consensus = f"[red]BEARISH ({sell_votes}/{valid_tfs}) · {avg_conf:.0f}%[/red]"
                else:
                    consensus = f"[yellow]MIXED ({buy_votes}/{valid_tfs}) · {avg_conf:.0f}%[/yellow]"

            matrix.add_row(ticker, price_str, *cells, consensus)

    console.print(matrix)
    console.print("[dim]No manual candlestick or indicator reading required — Ensemble Voter outputs live directional consensus directly.[/dim]\n")


def run_cli_dashboard(ticker="RELIANCE", interval="1h", period="730d"):
    console.clear()
    console.print(Panel("[bold orange3]QUANT[/bold orange3][bold white]CORE[/bold white] | [dim]Live Market Predictor[/dim]", border_style="orange3"))

    with console.status(f"[cyan]Fetching live market data for {ticker} ({interval})...[/cyan]", spinner="dots"):
        out = _predict_for_timeframe(ticker, interval)
        if "error" in out:
            console.print(f"[red]Error for {ticker}: {out['error']}[/red]")
            return

    df = out["df"]
    df_features = out["df_features"]
    results = out["results"]
    sentiment = out["sentiment"]
    latest_close = out["last_price"]
    latest_volume = int(df['Volume'].iloc[-1])

    sent_text = "NEUTRAL"
    sent_color = "gray"
    if sentiment > 0.05:
        sent_text = "BULLISH"
        sent_color = "green"
    elif sentiment < -0.05:
        sent_text = "BEARISH"
        sent_color = "red"

    latest_vix = float(df_features['VIX_Close'].iloc[-1])
    latest_spy_ret = float(df_features['SPY_Return'].iloc[-1]) * 100
    spy_color = "green" if latest_spy_ret >= 0 else "red"

    ensemble = results.get("Ensemble Voter", {})
    live_direction = "BULLISH" if ensemble.get("prediction") == 1 else "BEARISH"
    direction_color = "green" if live_direction == "BULLISH" else "red"

    signal_status = (
        f"[bold {direction_color}]STRONG {live_direction} SIGNAL[/bold {direction_color}]"
        if ensemble.get("is_confident")
        else f"[{direction_color}]{live_direction} (LOW CONFIDENCE)[/{direction_color}]"
    )

    currency = "$" if ("." in ticker and not ticker.endswith((".NS", ".BO"))) else "₹"
    console.print("\n[bold]MARKET CONTEXT[/bold]")
    ctx_table = Table(show_header=False, box=box.SIMPLE)
    ctx_table.add_row("Ticker / Interval:", f"{ticker} ({interval})")
    ctx_table.add_row("Last Price:", f"{currency}{latest_close:,.2f}")
    ctx_table.add_row("Volume:", f"{latest_volume:,}")
    ctx_table.add_row("Sentiment Proxy:", f"[{sent_color}]{sent_text}[/{sent_color}] ({sentiment:.2f})")
    ctx_table.add_row("Nifty 50 Return:", f"[{spy_color}]{latest_spy_ret:+.2f}%[/{spy_color}]")
    ctx_table.add_row("India VIX Index:", f"{latest_vix:.2f}")
    console.print(ctx_table)

    console.print("\n[bold]ENSEMBLE OUTPUT[/bold]")
    ens_table = Table(box=box.ROUNDED, border_style=direction_color)
    ens_table.add_column("Primary Signal", justify="center", style="bold")
    ens_table.add_column("Confidence", justify="center")
    ens_table.add_column("Vote Split", justify="center")

    ens_table.add_row(
        signal_status,
        f"{(ensemble.get('confidence', 0)*100):.1f}%",
        ensemble.get("vote_split", "N/A")
    )
    console.print(ens_table)

    console.print("\n[bold]MODEL MATRIX BREAKDOWN[/bold]")
    matrix = Table(box=box.MINIMAL_DOUBLE_HEAD)
    matrix.add_column("Algorithm")
    matrix.add_column("Prediction", justify="right")
    matrix.add_column("Confidence", justify="right")
    matrix.add_column("Signal", justify="right")

    ordered_names = ["Candle Pattern GBM", "LSTM Neural Net", "Candle CNN", "Random Forest", "Gradient Boosting", "Logistic Regression"]

    for name in ordered_names:
        m = results.get(name)
        if not m:
            continue

        pred_text = "[green]BULLISH[/green]" if m["prediction"] == 1 else "[red]BEARISH[/red]"
        conf_text = f"{(m['confidence']*100):.1f}%"
        sig_text = "[orange3]ACTIVE[/orange3]" if m["is_confident"] else "[dim]IGNORE[/dim]"

        matrix.add_row(name, pred_text, conf_text, sig_text)

    console.print(matrix)
    console.print("\n[dim]Pipeline execution complete.[/dim]\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="QuantCore Live NSE Stock Predictor")
    parser.add_argument("--ticker", type=str, default="RELIANCE", help="Single stock ticker symbol")
    parser.add_argument("--interval", type=str, default="1h", choices=["5m", "15m", "1h", "1d"], help="Timeframe interval")
    parser.add_argument("--period", type=str, default="730d", help="Historical period")
    parser.add_argument("--multi", action="store_true", help="Run chartless 5m / 15m / 1h / 1d multi-timeframe matrix scanner")
    parser.add_argument(
        "--tickers",
        type=str,
        default="RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,SBIN,M&M,BEL",
        help="Comma-separated NSE tickers for --multi mode"
    )
    args = parser.parse_args()

    try:
        if args.multi:
            ticker_list = [t.strip() for t in args.tickers.split(",") if t.strip()]
            run_multi_timeframe_scanner(ticker_list)
        else:
            run_cli_dashboard(args.ticker, args.interval, args.period)
    except KeyboardInterrupt:
        console.print("\n[dim]Pipeline aborted by user.[/dim]")
