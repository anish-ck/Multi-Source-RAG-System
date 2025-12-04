# Quick Start Guide

Get your Multi-Source RAG system running in 15 minutes!

## Prerequisites Checklist

- [ ] Google Cloud account with billing enabled
- [ ] Python 3.11+ installed
- [ ] gcloud CLI installed
- [ ] Vertex AI Vector Search index and endpoint created

## 5-Minute Setup

### 1. Authenticate with Google Cloud

```bash
gcloud auth login
gcloud config set project cognel
gcloud auth application-default login
```

### 2. Clone and Install

```bash
cd multi-source-rag2
python -m venv venv

# Windows
.\venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment

Copy `.env.example` to `.env`:

```bash
# Windows
copy .env.example .env

# Mac/Linux
cp .env.example .env
```

Edit `.env` with your values from GCP:
- Get INDEX_ID and ENDPOINT_ID from Vertex AI Vector Search console
- Verify other values match your GCP setup

### 4. Initialize Firestore

```bash
python scripts/init_firestore.py
```

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## First Steps in the App

1. **Upload Documents** (sidebar):
   - Upload a PDF file, or
   - Enter a website URL, or
   - Upload a CSV file

2. **Click "Process Documents"**
   - Wait for processing to complete
   - Documents will be chunked, embedded, and indexed

3. **Ask Questions** (main interface):
   - Type your question in the chat input
   - View the answer with source citations
   - Expand "View Sources" to see references

## Example Queries

Once you've uploaded documents, try:

- "Summarize the main points from the uploaded documents"
- "What does the documentation say about [topic]?"
- "Compare [concept A] and [concept B]"
- "What are the key findings in the report?"

## Troubleshooting

### "Authentication error"
```bash
gcloud auth application-default login
```

### "Firestore permission denied"
```bash
gcloud projects add-iam-policy-binding cognel \
    --member="user:YOUR_EMAIL@gmail.com" \
    --role="roles/datastore.user"
```

### "Vector Search endpoint not found"
- Verify INDEX_ID and ENDPOINT_ID in `.env`
- Check endpoints exist: `gcloud ai index-endpoints list --region=us-central1`

### "Module not found"
```bash
pip install -r requirements.txt --upgrade
```

## What's Happening Under the Hood?

When you upload documents:

1. **Ingestion**: PDFs/Web/CSV → Text extraction
2. **Processing**: Cleaning → Chunking → Metadata extraction
3. **Storage**: Chunks → Firestore
4. **Indexing**: Text → Embeddings (text-embedding-005) → Vector Search
5. **Graph**: Entities & relationships → Knowledge graph

When you ask a question:

1. **Query Embedding**: Question → Vector (text-embedding-005)
2. **Multi-Retrieval**: 
   - Vector Search (similarity)
   - Sentence Window (context)
   - Knowledge Graph (entities)
3. **Re-ranking**: Reciprocal Rank Fusion + Semantic scoring
4. **Generation**: Context + Query → Gemini 2.0 Flash → Answer with citations

## Next Steps

- **Deploy to Cloud Run**: Run `.\scripts\deploy.ps1` (Windows) or `./scripts/deploy.sh` (Mac/Linux)
- **Add Authentication**: Modify `app.py` to add user authentication
- **Scale Up**: Adjust vector index parameters for larger datasets
- **Monitor Costs**: Set up budget alerts in GCP Console

## Cost Estimates (Monthly)

For moderate usage (~1000 queries/month):

- Vertex AI Embeddings: ~$5-10
- Gemini 2.0 Flash: ~$10-20
- Vector Search: ~$20-40
- Firestore: ~$1-5
- Cloud Storage: ~$1-2
- Cloud Run: ~$0-5 (free tier)

**Total**: ~$40-80/month

💡 **Tip**: Use gemini-1.5-flash instead of 2.0-flash to reduce costs by 50%

## Getting Help

- Check `SETUP.md` for detailed setup instructions
- Review `examples/usage_examples.py` for code examples
- Check Google Cloud Console logs for errors
- Verify API quotas and limits

## Development Mode

For development with hot reload:

```bash
streamlit run app.py --server.runOnSave=true
```

Run tests:

```bash
pytest tests/ -v
```

## Production Deployment

See `SETUP.md` for complete production deployment guide including:
- VPC configuration
- IAM roles and permissions
- Monitoring and logging
- Security best practices
- Backup and disaster recovery

---

🎉 **You're all set!** Start uploading documents and asking questions!
