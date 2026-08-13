import os
import sys
import logging
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.text import Text
from rich import box

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_fetcher import fetch_stock_data, fetch_news_sentiment
from feature_engineering import add_features
from models import MarketPredictor

# Disable basic logging info to keep terminal clean
logging.getLogger().setLevel(logging.ERROR)

console = Console()

def run_cli_dashboard(ticker="RELIANCE", interval="1h", period="730d"):
    console.clear()
    console.print(Panel(f"[bold orange3]QUANT[/bold orange3][bold white]CORE[/bold white] | [dim]Live Market Predictor[/dim]", border_style="orange3"))
    
    with console.status(f"[cyan]Fetching live market data for {ticker}...[/cyan]", spinner="dots"):
        df = fetch_stock_data(ticker=ticker, period=period, interval=interval)
        if df.empty:
            console.print(f"[red]Error: Could not fetch data for {ticker}[/red]")
            return
            
        sentiment = fetch_news_sentiment(ticker)
        
        timeframe = "hourly" if interval in ["1h", "5m", "15m", "30m"] else "daily"
        try:
            df_features = add_features(df, current_sentiment=sentiment, move_threshold=0.0, timeframe=timeframe)
        except Exception as e:
            console.print(f"[red]Feature engineering failed: {e}[/red]")
            return

    with console.status("[cyan]Loading intelligence models & running inference...[/cyan]", spinner="dots"):
        predictor = MarketPredictor()
        
        saved_dir = os.path.join(os.path.dirname(__file__), 'src', 'saved_models')
        try:
            predictor.load_models(saved_dir)
            results = predictor.infer_live(df_features)
        except Exception as e:
            console.print(f"[red]Inference failed or models not found. Did you run train_worker.py?[/red]\nError: {e}")
            return

    # Extract Data
    latest_close = float(df['Close'].iloc[-1])
    latest_volume = int(df['Volume'].iloc[-1])
    
    sent_text = "NEUTRAL"
    sent_color = "gray"
    if sentiment > 0.05:
        sent_text = "BULLISH"
        sent_color = "green"
    elif sentiment < -0.05:
        sent_text = "BEARISH"
        sent_color = "red"
        
    latest_vix = df_features['VIX_Close'].iloc[-1]
    latest_spy_ret = df_features['SPY_Return'].iloc[-1] * 100
    spy_color = "green" if latest_spy_ret >= 0 else "red"

    ensemble = results.get("Ensemble Voter", {})
    live_direction = "BULLISH" if ensemble.get("prediction") == 1 else "BEARISH"
    direction_color = "green" if live_direction == "BULLISH" else "red"
    
    signal_status = f"[bold {direction_color}]STRONG {live_direction} SIGNAL[/bold {direction_color}]" if ensemble.get("is_confident") else "[dim]WEAK SIGNAL (NO TRADE)[/dim]"
    
    # Render Output Sections
    console.print("\n[bold]MARKET CONTEXT[/bold]")
    ctx_table = Table(show_header=False, box=box.SIMPLE)
    ctx_table.add_row("Last Price:", f"${latest_close:.2f}")
    ctx_table.add_row("Volume:", f"{latest_volume:,}")
    ctx_table.add_row("News Sentiment:", f"[{sent_color}]{sent_text}[/{sent_color}] ({sentiment:.2f})")
    is_indian = ticker.endswith(".NS") or ticker.endswith(".BO")
    index_name = "Nifty 50 Return:" if is_indian else "S&P 500 Return:"
    vix_name = "India VIX Index:" if is_indian else "VIX Index:"
    
    ctx_table.add_row(index_name, f"[{spy_color}]{latest_spy_ret:+.2f}%[/{spy_color}]")
    ctx_table.add_row(vix_name, f"{latest_vix:.2f}")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, default="RELIANCE", help="Stock ticker symbol")
    parser.add_argument("--interval", type=str, default="1h", help="K-line interval")
    parser.add_argument("--period", type=str, default="730d", help="Historical period")
    args = parser.parse_args()
    
    try:
        run_cli_dashboard(args.ticker, args.interval, args.period)
    except KeyboardInterrupt:
        console.print("\n[dim]Pipeline aborted by user.[/dim]")
