#!/bin/bash

# Deploy Multi-Source RAG to Cloud Run

set -e

echo "🚀 Deploying Multi-Source RAG to Cloud Run..."

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Build and deploy
echo "📦 Building container and deploying..."

gcloud run deploy multi-source-rag \
    --source . \
    --region $GCP_REGION \
    --platform managed \
    --allow-unauthenticated \
    --memory 2Gi \
    --cpu 2 \
    --timeout 300 \
    --set-env-vars "GCP_PROJECT_ID=$GCP_PROJECT_ID,GCP_REGION=$GCP_REGION,GCS_BUCKET=$GCS_BUCKET,INDEX_ID=$INDEX_ID,ENDPOINT_ID=$ENDPOINT_ID,FIRESTORE_DATABASE=$FIRESTORE_DATABASE,EMBEDDING_MODEL=$EMBEDDING_MODEL,GENERATION_MODEL=$GENERATION_MODEL"

echo "✅ Deployment complete!"
echo "🌐 Access your application at the URL provided above"
