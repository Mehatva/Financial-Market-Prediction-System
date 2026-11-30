import os
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()


def run_command(cmd, shell=True):
    result = subprocess.run(cmd, shell=shell, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
    return result.stdout


def main():
    print("🚀 Starting End-of-Day Sync from AWS...")
    pem_path = os.getenv("EC2_PEM_PATH", os.path.expanduser("~/.ssh/bot-key.pem"))
    remote = os.getenv("EC2_REMOTE", "ubuntu@your-ec2-ip")

    # 1. Run Export on AWS
    print("📡 Requesting data export from AWS...")
    # We use semicolon to ensure cp runs even if python script has a warning
    run_command(
        f'ssh -i "{pem_path}" {remote} "cd ~/Financial-Market-Prediction-System && '
        f'docker exec -t trading_bot_exec_prod python3 src/analysis/export_aws_data.py && '
        f'docker cp trading_bot_exec_prod:/app/trades_export.csv . && '
        f'docker cp trading_bot_exec_prod:/app/history_export.csv ."'
    )

    # 2. Download CSVs
    print("📥 Downloading latest data...")
    # Use -q to suppress scp output
    run_command(f'scp -q -i "{pem_path}" {remote}:~/Financial-Market-Prediction-System/history_export.csv .')
    run_command(f'scp -q -i "{pem_path}" {remote}:~/Financial-Market-Prediction-System/trades_export.csv .')
    
    # 3. Update Local DB
    print("🗄️ Updating local analysis database...")
    run_command('python3 src/analysis/update_local_db.py')
    
    # 4. Generate Report
    print("\n" + "═"*50)
    subprocess.run('python3 src/analysis/generate_report.py', shell=True)
    print("═"*50)

if __name__ == "__main__":
    main()
