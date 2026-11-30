#!/bin/bash

# Trading Bot — AWS Deployment Script
# Targets: Set EC2_REMOTE and EC2_PEM_PATH in your .env or shell

if [ -f .env ]; then
    set -a; source .env; set +a
fi

PEM_PATH="${EC2_PEM_PATH:-$HOME/.ssh/bot-key.pem}"
REMOTE="${EC2_REMOTE:-ubuntu@your-ec2-ip}"
TARGET_DIR="~/Financial-Market-Prediction-System"
IMAGE_NAME="financial-market-prediction-system-bot:latest"
TAR_FILE="bot-image.tar.gz"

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

# 2. Build Image Locally for AMD64
echo "🏗️ Building Docker image locally (linux/amd64)..."
docker buildx build --platform linux/amd64 -t $IMAGE_NAME .

echo "📦 Exporting Docker image..."
docker save $IMAGE_NAME | gzip > $TAR_FILE

echo "🚀 Uploading image to AWS (this may take a minute)..."
scp -i $PEM_PATH $TAR_FILE $REMOTE:$TARGET_DIR/

# 3. Restart Containers
echo "🧹 Freeing up disk space on AWS..."
ssh -i $PEM_PATH $REMOTE "docker system prune -a -f"

echo "🔄 Loading image and restarting containers on AWS..."
ssh -i $PEM_PATH $REMOTE "cd $TARGET_DIR && docker load -i $TAR_FILE && docker compose -f docker-compose_prod.yml up -d && rm $TAR_FILE"

echo "🗑️ Cleaning up local archive..."
rm $TAR_FILE

echo "✅ Deployment Complete!"
