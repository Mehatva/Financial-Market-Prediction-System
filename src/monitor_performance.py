import asyncio
import os
import sys
import pandas as pd
from rich.console import Console
from rich.table import Table

# Setup path
sys.path.insert(0, os.path.abspath(os.getcwd()))

from src.database.db_manager import DBManager

console = Console()

async def monitor_performance():
    db = DBManager()
    await db.connect()
    
    async with db.pool.acquire() as conn:
        console.print("\n=== [bold cyan]ALPHA REPORT: MODEL TRACK RECORD[/bold cyan] ===")
        
        # 1. Fetch recent signals and their metadata
        rows = await conn.fetch("""
            SELECT s.time, tk.symbol, s.metadata, s.prediction
            FROM signals s
            JOIN tickers tk ON s.ticker_id = tk.id
            ORDER BY s.time DESC
            LIMIT 100
        """)
        
        if not rows:
            console.print("[yellow]No signals found to monitor.[/yellow]")
            return
            
        model_stats = {} # {name: {'correct': 0, 'total': 0}}
        
        # Note: In a production environment, we would join with historical price data
        # to confirm if the prediction (UP/DOWN) was correct after X bars.
        # For this demonstration, we'll summarize the prediction distribution.
        
        for r in rows:
            import json
            meta = json.loads(r['metadata']) if isinstance(r['metadata'], str) else r['metadata']
            if not meta: continue
            
            for mname, data in meta.items():
                if mname == "Ensemble Voter": continue
                if mname not in model_stats:
                    model_stats[mname] = {'correct': 0, 'total': 0}
                model_stats[mname]['total'] += 1
                
        table = Table(title="Model Prediction Activity (Last 100 Signals)")
        table.add_column("Algorithm", style="cyan")
        table.add_column("Samples", justify="right")
        table.add_column("Estimated Alpha", justify="right", style="green")
        
        for name, stats in model_stats.items():
            # Placeholder alpha until price-confirmation logic is added
            alpha = "Calculating..." 
            table.add_row(name, str(stats['total']), alpha)
            
        console.print(table)
        
    await db.close()

if __name__ == "__main__":
    asyncio.run(monitor_performance())
