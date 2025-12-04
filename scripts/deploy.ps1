# Deploy Multi-Source RAG to Cloud Run (PowerShell)

Write-Host "🚀 Deploying Multi-Source RAG to Cloud Run..." -ForegroundColor Green

# Load environment variables from .env file
if (Test-Path .env) {
    Get-Content .env | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

$GCP_PROJECT_ID = $env:GCP_PROJECT_ID
$GCP_REGION = $env:GCP_REGION
$GCS_BUCKET = $env:GCS_BUCKET
$INDEX_ID = $env:INDEX_ID
$ENDPOINT_ID = $env:ENDPOINT_ID
$FIRESTORE_DATABASE = $env:FIRESTORE_DATABASE
$EMBEDDING_MODEL = $env:EMBEDDING_MODEL
$GENERATION_MODEL = $env:GENERATION_MODEL

Write-Host "📦 Building container and deploying..." -ForegroundColor Yellow

gcloud run deploy multi-source-rag `
    --source . `
    --region $GCP_REGION `
    --platform managed `
    --allow-unauthenticated `
    --memory 2Gi `
    --cpu 2 `
    --timeout 300 `
    --set-env-vars "GCP_PROJECT_ID=$GCP_PROJECT_ID,GCP_REGION=$GCP_REGION,GCS_BUCKET=$GCS_BUCKET,INDEX_ID=$INDEX_ID,ENDPOINT_ID=$ENDPOINT_ID,FIRESTORE_DATABASE=$FIRESTORE_DATABASE,EMBEDDING_MODEL=$EMBEDDING_MODEL,GENERATION_MODEL=$GENERATION_MODEL"

if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Deployment complete!" -ForegroundColor Green
    Write-Host "🌐 Access your application at the URL provided above" -ForegroundColor Cyan
} else {
    Write-Host "❌ Deployment failed!" -ForegroundColor Red
}
