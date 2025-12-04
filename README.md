# Advanced Multi-Source RAG for Enterprise Knowledge Base

A production-ready Q&A system that ingests data from multiple sources (PDFs, websites, CSV/databases), uses multiple retrievers (vector search + sentence window + graph-based), fuses and re-ranks results, then sends to Gemini 2.0 Flash for generation. Deployed via Streamlit with full GCP integration.

## 🏗️ Architecture

1. **Streamlit UI** - File upload and query interface
2. **Data Ingestion** - PDF, Web, CSV loaders
3. **Firestore** - Unified document storage
4. **Processing** - Chunking, cleaning, metadata tagging
5. **Indexing** - Vertex AI Vector Search + Graph Index
6. **Multi-Retriever** - Vector + Sentence-Window + Graph-based
7. **Re-Ranking** - Semantic relevance with Gemini
8. **Query Construction** - Optimized context assembly
9. **Generation** - Gemini 2.0 Flash with citations
10. **Response Format** - Structured answers with sources

## 🚀 Features

- ✅ Multi-source ingestion (PDF, web, CSV)
- ✅ Vertex AI Vector Search integration
- ✅ Firestore document management
- ✅ Multiple retrieval strategies
- ✅ Semantic re-ranking
- ✅ Source citation tracking
- ✅ Streamlit web interface
- ✅ GCP Cloud Run deployment ready

## 📋 Prerequisites

1. Google Cloud Project with billing enabled
2. Required APIs enabled:
   ```bash
   gcloud services enable aiplatform.googleapis.com
   gcloud services enable firestore.googleapis.com
   gcloud services enable storage-api.googleapis.com
   gcloud services enable run.googleapis.com
   ```

3. Vertex AI Vector Search index and endpoint created
4. Firestore database created
5. GCS bucket for storage

## 🛠️ Setup

### 1. Clone and Install

```bash
cd multi-source-rag2
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and update with your values:

```bash
cp .env.example .env
```

### 3. Authenticate with GCP

```bash
gcloud auth application-default login
gcloud config set project cognel
```

### 4. Initialize Firestore Collections

```bash
python scripts/init_firestore.py
```

### 5. Run the Application

```bash
streamlit run app.py
```

## 📁 Project Structure

```
multi-source-rag2/
├── app.py                          # Streamlit main app
├── config/
│   ├── __init__.py
│   └── settings.py                 # Configuration management
├── ingestion/
│   ├── __init__.py
│   ├── pdf_loader.py               # PDF processing
│   ├── web_loader.py               # Web scraping
│   └── csv_loader.py               # CSV/database loading
├── storage/
│   ├── __init__.py
│   ├── firestore_manager.py        # Firestore operations
│   └── gcs_manager.py              # GCS operations
├── processing/
│   ├── __init__.py
│   ├── chunker.py                  # Text chunking
│   ├── cleaner.py                  # Text cleaning
│   └── metadata.py                 # Metadata extraction
├── indexing/
│   ├── __init__.py
│   ├── vertex_ai_index.py          # Vertex AI Vector Search
│   └── graph_index.py              # Knowledge graph indexing
├── retrieval/
│   ├── __init__.py
│   ├── vector_retriever.py         # Vector similarity search
│   ├── sentence_window_retriever.py # Sentence window retrieval
│   └── graph_retriever.py          # Graph-based retrieval
├── reranking/
│   ├── __init__.py
│   └── semantic_reranker.py        # Context fusion and re-ranking
├── generation/
│   ├── __init__.py
│   └── gemini_generator.py         # Gemini-based generation
├── scripts/
│   ├── init_firestore.py           # Initialize Firestore
│   └── deploy.sh                   # Deployment script
└── tests/
    └── test_*.py                   # Unit tests
```

## 🔧 Usage

### Upload Documents

1. Launch the Streamlit app
2. Use the sidebar to upload PDFs or enter website URLs
3. Add CSV files or database connection strings
4. Click "Process Documents" to ingest

### Query the System

1. Enter your question in natural language
2. The system will:
   - Retrieve relevant chunks using multiple retrievers
   - Re-rank results by semantic relevance
   - Generate answer with Gemini 2.0 Flash
   - Provide source citations

### Example Queries

- "What are the key findings in the Q3 financial report?"
- "Summarize the customer feedback from the survey data"
- "What does the documentation say about API authentication?"

## 🌐 Deployment

### Deploy to Cloud Run

```bash
# Build and deploy
./scripts/deploy.sh

# Or manually
gcloud run deploy multi-source-rag \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GCP_PROJECT_ID=cognel
```

## 🧪 Testing

```bash
pytest tests/
```

## 📊 Monitoring

Monitor your application in GCP Console:
- Cloud Run metrics
- Vertex AI endpoint usage
- Firestore operations
- GCS storage

## 🔐 Security

- Use service accounts with minimal permissions
- Enable VPC Service Controls
- Implement authentication for production
- Regularly rotate API keys

## 📝 License

MIT License

## 👥 Contributors

Built following the Advanced Multi-Source RAG architecture pattern.

## 🆘 Support

For issues and questions, please open a GitHub issue.
