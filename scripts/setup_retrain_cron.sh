#!/bin/bash

# Setup Cron Job for Weekly ML Retraining on AWS
# This will execute train_all_worker.py every Saturday at 10:00 AM

PROJECT_DIR="/home/ubuntu/Financial-Market-Prediction-System"
LOG_FILE="$PROJECT_DIR/logs/retrain.log"
PYTHON_BIN="$PROJECT_DIR/venv/bin/python"

# Create a cron job entry
CRON_ENTRY="0 10 * * 6 cd $PROJECT_DIR && $PYTHON_BIN train_all_worker.py >> $LOG_FILE 2>&1"

# Check if the cron job already exists
(crontab -l 2>/dev/null | grep -F "train_all_worker.py") >/dev/null 2>&1
if [ $? -eq 0 ]; then
    echo "Cron job already exists."
else
    # Append the new cron job
    (crontab -l 2>/dev/null; echo "$CRON_ENTRY") | crontab -
    echo "Successfully installed weekly retraining cron job."
fi
