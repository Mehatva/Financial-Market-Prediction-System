#!/bin/bash

# Trading Bot — AWS Deployment Script
# Targets: ubuntu@13.233.216.231

PEM_PATH="$HOME/.ssh/bot-key.pem"
REMOTE="ubuntu@13.233.216.231"
TARGET_DIR="~/Financial-Market-Prediction-System"

echo "🚀 Starting Deployment to AWS ($REMOTE)..."

# 1. Sync Files
echo "📦 Syncing files via rsync..."
rsync -avz -e "ssh -i $PEM_PATH" \
    --exclude 'venv' \
    --exclude '.git' \
    --exclude 'postgres_data' \
    --exclude 'logs' \
    --exclude 'models' \
    --exclude 'data_cache' \
    --exclude '__pycache__' \
    ./ $REMOTE:$TARGET_DIR/

# 2. Restart Containers
echo "🏗️ Restarting Docker containers..."
ssh -i $PEM_PATH $REMOTE "cd $TARGET_DIR && docker compose -f docker-compose_prod.yml up --build -d"

echo "✅ Deployment Complete!"
