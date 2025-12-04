# Multi-Source RAG Setup Guide

## Prerequisites

1. **Google Cloud Account** with billing enabled
2. **gcloud CLI** installed and configured
3. **Python 3.11+** installed
4. **Git** (optional)

## Step 1: Enable Required APIs

```bash
# Authenticate with Google Cloud
gcloud auth login
gcloud config set project cognel

# Enable required APIs
gcloud services enable aiplatform.googleapis.com
gcloud services enable firestore.googleapis.com
gcloud services enable storage-api.googleapis.com
gcloud services enable run.googleapis.com
gcloud services enable cloudbuild.googleapis.com
```

## Step 2: Create Firestore Database

```bash
# Create Firestore database in Native mode
gcloud firestore databases create \
    --database=multisource-rag \
    --location=us-central1 \
    --type=firestore-native
```

## Step 3: Create GCS Bucket

```bash
# Create storage bucket
gsutil mb -p cognel -c STANDARD -l us-central1 gs://cognel-rag-bucket/

# Set bucket permissions (optional - for public access)
gsutil iam ch allUsers:objectViewer gs://cognel-rag-bucket/
```

## Step 4: Create Vertex AI Vector Search Index

### Option A: Using Console

1. Go to Vertex AI > Vector Search in Google Cloud Console
2. Click "Create Index"
3. Configure:
   - **Index Name**: `multi-source-rag-index`
   - **Region**: `us-central1`
   - **Dimensions**: `768` (for text-embedding-005)
   - **Algorithm**: `Tree-AH` (recommended for production)
   - **Distance Measure**: `DOT_PRODUCT_DISTANCE`

### Option B: Using gcloud

```bash
# Create index (simplified - adjust parameters as needed)
gcloud ai indexes create \
    --display-name=multi-source-rag-index \
    --metadata-file=index_metadata.json \
    --region=us-central1
```

Create `index_metadata.json`:
```json
{
  "contentsDeltaUri": "gs://cognel-rag-bucket/index-data",
  "config": {
    "dimensions": 768,
    "approximateNeighborsCount": 150,
    "distanceMeasureType": "DOT_PRODUCT_DISTANCE",
    "algorithm_config": {
      "treeAhConfig": {
        "leafNodeEmbeddingCount": 10000,
        "leafNodesToSearchPercent": 7
      }
    }
  }
}
```

### Deploy Index to Endpoint

```bash
# Create endpoint
gcloud ai index-endpoints create \
    --display-name=multi-source-rag-endpoint \
    --region=us-central1

# Deploy index to endpoint
gcloud ai index-endpoints deploy-index ENDPOINT_ID \
    --deployed-index-id=deployed_rag_index \
    --display-name=deployed-rag-index \
    --index=INDEX_ID \
    --region=us-central1
```

## Step 5: Set Up Application Credentials

### Option A: Application Default Credentials (Recommended for local dev)

```bash
gcloud auth application-default login
```

### Option B: Service Account Key

```bash
# Create service account
gcloud iam service-accounts create rag-service-account \
    --display-name="RAG Service Account"

# Grant necessary permissions
gcloud projects add-iam-policy-binding cognel \
    --member="serviceAccount:rag-service-account@cognel.iam.gserviceaccount.com" \
    --role="roles/aiplatform.user"

gcloud projects add-iam-policy-binding cognel \
    --member="serviceAccount:rag-service-account@cognel.iam.gserviceaccount.com" \
    --role="roles/datastore.user"

gcloud projects add-iam-policy-binding cognel \
    --member="serviceAccount:rag-service-account@cognel.iam.gserviceaccount.com" \
    --role="roles/storage.admin"

# Create and download key
gcloud iam service-accounts keys create service-account-key.json \
    --iam-account=rag-service-account@cognel.iam.gserviceaccount.com
```

## Step 6: Configure Environment

1. Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

2. Edit `.env` with your values:
```env
GCP_PROJECT_ID=cognel
GCP_REGION=us-central1
GCS_BUCKET=cognel-rag-bucket
INDEX_ID=7047370355765149696
ENDPOINT_ID=4440956051889586176
FIRESTORE_DATABASE=multisource-rag
EMBEDDING_MODEL=text-embedding-005
GENERATION_MODEL=gemini-2.0-flash
```

## Step 7: Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 8: Initialize Firestore

```bash
python scripts/init_firestore.py
```

## Step 9: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## Step 10: Deploy to Cloud Run (Optional)

### Windows (PowerShell):
```powershell
.\scripts\deploy.ps1
```

### Mac/Linux:
```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh
```

## Troubleshooting

### Authentication Issues
```bash
# Clear and re-authenticate
gcloud auth revoke
gcloud auth login
gcloud auth application-default login
```

### Firestore Permission Issues
```bash
# Verify Firestore is enabled
gcloud firestore databases list

# Check IAM permissions
gcloud projects get-iam-policy cognel
```

### Vector Search Issues
```bash
# List indexes
gcloud ai indexes list --region=us-central1

# List endpoints
gcloud ai index-endpoints list --region=us-central1
```

## Next Steps

1. **Upload Documents**: Use the sidebar to upload PDFs, enter URLs, or upload CSV files
2. **Ask Questions**: Use the chat interface to query your knowledge base
3. **Monitor Usage**: Check Google Cloud Console for API usage and costs

## Cost Optimization

- Use **text-embedding-004** instead of 005 for lower costs (change in .env)
- Use **gemini-1.5-flash** instead of 2.0-flash for cheaper generation
- Set up budget alerts in Google Cloud Console
- Delete unused indexes and endpoints

## Security Best Practices

1. Never commit `.env` or service account keys to Git
2. Use IAM roles with minimum necessary permissions
3. Enable VPC Service Controls for production
4. Implement authentication in the Streamlit app for production use
5. Regularly rotate service account keys

## Support

For issues:
1. Check Google Cloud Console logs
2. Review Streamlit logs in terminal
3. Verify API quotas in Google Cloud Console
4. Check Firestore indexes and data
