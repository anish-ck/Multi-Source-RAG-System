# Vector Search Index Setup Guide

## Current Issue

The Vector Search index ID `7047370355765149696` is not found. You need to either:
1. Create a new Vector Search index, OR
2. Use an existing index if you have one

## Option 1: Create New Vector Search Index (Recommended)

### Step 1: Prepare Index Data Directory

```bash
# Create a directory in your GCS bucket for index data
gsutil mb -p cognel -l us-central1 gs://cognel-rag-bucket/
gsutil mkdir gs://cognel-rag-bucket/index-data/
```

### Step 2: Create the Index

Run this in PowerShell:

```powershell
# Set variables
$PROJECT_ID = "cognel"
$REGION = "us-central1"
$INDEX_NAME = "multi-source-rag-index"

# Create the index
gcloud ai indexes create `
    --display-name=$INDEX_NAME `
    --region=$REGION `
    --project=$PROJECT_ID `
    --metadata-file=vertex-index-config.json
```

Create `vertex-index-config.json` in your project root:

```json
{
  "contentsDeltaUri": "gs://cognel-rag-bucket/index-data",
  "config": {
    "dimensions": 768,
    "approximateNeighborsCount": 150,
    "distanceMeasureType": "DOT_PRODUCT_DISTANCE",
    "algorithmConfig": {
      "treeAhConfig": {
        "leafNodeEmbeddingCount": 10000,
        "leafNodesToSearchPercent": 7
      }
    }
  }
}
```

### Step 3: Create Index Endpoint

```powershell
# Create endpoint
gcloud ai index-endpoints create `
    --display-name=multi-source-rag-endpoint `
    --region=$REGION `
    --project=$PROJECT_ID

# This will output an ENDPOINT_ID - save it!
```

### Step 4: Deploy Index to Endpoint

```powershell
# Replace INDEX_ID and ENDPOINT_ID with your values
$INDEX_ID = "YOUR_INDEX_ID_HERE"
$ENDPOINT_ID = "YOUR_ENDPOINT_ID_HERE"

gcloud ai index-endpoints deploy-index $ENDPOINT_ID `
    --deployed-index-id=deployed-rag-index `
    --display-name=deployed-rag-index `
    --index=$INDEX_ID `
    --region=$REGION `
    --project=$PROJECT_ID
```

### Step 5: Update .env File

Update your `.env` file with the new IDs:

```env
INDEX_ID=YOUR_NEW_INDEX_ID
ENDPOINT_ID=YOUR_NEW_ENDPOINT_ID
```

## Option 2: Use Without Vector Search (Temporary)

If you want to test the app without Vector Search, modify the retrieval to skip vector search:

1. The app will still work with Graph-based retrieval
2. Upload documents and they'll be stored in Firestore
3. Queries will use the knowledge graph only

## Option 3: Use Alternative - FAISS (Local Testing)

For local testing without GCP costs, I can modify the code to use FAISS instead of Vertex AI Vector Search.

---

## Current App Status

✅ **Working:**
- Streamlit UI is running
- Document upload interface
- Firestore connection
- Gemini model connection
- Knowledge graph building

⚠️ **Needs Setup:**
- Vertex AI Vector Search index
- Index endpoint deployment

## Quick Test Without Vector Search

To test the app now without waiting for Vector Search setup:

1. Open http://localhost:8501
2. The app is running but vector search will fail
3. You can still:
   - Upload documents (they'll be stored in Firestore)
   - Build knowledge graph
   - See the UI

## Next Steps

Choose one option:

**A. Full Production Setup** (30-60 minutes)
- Follow Option 1 above to create Vector Search index
- Deploy to endpoint
- Update .env with new IDs
- Restart Streamlit

**B. Quick Local Testing** (5 minutes)
- Let me modify the code to use FAISS locally
- No GCP Vector Search needed
- Test the full pipeline locally

**C. Graph-Only Mode** (Immediate)
- Use the app with graph retrieval only
- No vector search needed
- Limited accuracy but functional

Which option would you like to proceed with?
