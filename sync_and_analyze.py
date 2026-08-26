import os
import subprocess
import sys

def run_command(cmd, shell=True):
    result = subprocess.run(cmd, shell=shell, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
    return result.stdout

def main():
    print("🚀 Starting End-of-Day Sync from AWS...")
    
    # 1. Run Export on AWS
    print("📡 Requesting data export from AWS...")
    # We use semicolon to ensure cp runs even if python script has a warning
    run_command('ssh -i ~/Downloads/bot-key.pem ubuntu@13.233.216.231 "cd ~/Financial-Market-Prediction-System && docker exec -t trading_bot_exec_prod python3 src/analysis/export_aws_data.py && docker cp trading_bot_exec_prod:/app/trades_export.csv . && docker cp trading_bot_exec_prod:/app/history_export.csv ."')
    
    # 2. Download CSVs
    print("📥 Downloading latest data...")
    # Use -q to suppress scp output
    run_command('scp -q -i ~/Downloads/bot-key.pem ubuntu@13.233.216.231:~/Financial-Market-Prediction-System/history_export.csv .')
    run_command('scp -q -i ~/Downloads/bot-key.pem ubuntu@13.233.216.231:~/Financial-Market-Prediction-System/trades_export.csv .')
    
    # 3. Update Local DB
    print("🗄️ Updating local analysis database...")
    run_command('python3 src/analysis/update_local_db.py')
    
    # 4. Generate Report
    print("\n" + "═"*50)
    subprocess.run('python3 src/analysis/generate_report.py', shell=True)
    print("═"*50)

if __name__ == "__main__":
    main()
