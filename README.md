# Advanced Multi-Source RAG System

Enterprise-grade Retrieval Augmented Generation (RAG) system built with Google Cloud Vertex AI, supporting multimodal document processing (PDF, CSV, BigQuery, Web) with intelligent multi-retriever architecture.

## 📸 Screenshots

### Main Interface
![Main Interface](assets/01.png)

### Chat Interface with Sources
![Chat Interface](assets/02.png)

## 🚀 Features

### Multi-Source Data Ingestion
- **PDF Processing**: Extract text, tables, and images with OCR support (Tesseract)
- **CSV/BigQuery**: Structured data from local files or BigQuery tables
- **Web Scraping**: Content extraction from URLs with sitemap support
- **Cloud Storage**: Native GCS integration for scalable document storage

### Advanced Processing
- **Multimodal Summarization**: Gemini-powered summarization for text, tables, and images
- **Intelligent Chunking**: Token-aware text splitting (10K tokens, tiktoken)
- **Metadata Enrichment**: Automatic tagging and classification

### Multi-Retriever Architecture
- **Vector Search**: Vertex AI Vector Search with text-embedding-005 (768 dims)
- **Multi-Vector Retrieval**: Search on summaries, retrieve full documents
- **Hybrid Re-ranking**: Reciprocal Rank Fusion + Gemini semantic scoring
- **Query Routing**: Intelligent strategy selection based on query type

### RAG Generation
- **Multimodal Context**: Process mixed text, tables, and images
- **Source Citations**: Automatic citation extraction and formatting
- **Streaming Support**: Real-time response generation

### Production-Ready
- **Persistent Storage**: Firestore for documents, Vertex AI for vectors
- **Scalable Architecture**: Batch processing, concurrent operations
- **Configuration Management**: YAML-based settings for all environments
- **Streamlit UI**: Full-featured web interface

## Prerequisites

- Python 3.11+
- Conda (Anaconda or Miniconda)
- Google Cloud SDK (`gcloud`)
- Google Cloud Project with Vertex AI API enabled
- System packages: `tesseract-ocr`, `poppler-utils`

## Quick Setup

### Option 1: Using the setup script (Recommended)

```bash
# Make the script executable
chmod +x setup.sh

## 📁 Project Structure

```
Multi-Source-RAG/
├── src/
│   ├── ingestion/          # Data loading modules
│   │   ├── pdf_loader.py        # PDF extraction
│   │   ├── csv_loader.py        # CSV/BigQuery
│   │   ├── web_scraper.py       # Web scraping
│   │   └── unified_loader.py    # Orchestrator
│   ├── processing/         # Document processing
│   │   ├── summarization.py     # Text/image summarization
│   │   └── chunking.py          # Token-aware chunking
│   ├── indexing/          # Storage layers
│   │   ├── document_store.py    # Firestore
│   │   └── vector_store.py      # Vertex AI Vector
│   ├── retrieval/         # Multi-retriever system
│   │   ├── multi_retriever.py   # Multi-vector retrieval
│   │   ├── reranker.py          # RRF + Gemini
│   │   └── query_router.py      # Query classification
│   ├── generation/        # RAG chains
│   │   └── rag_chain.py         # Multimodal RAG
│   └── ui/               # Streamlit interface
│       └── streamlit_app.py
├── config/
│   ├── config.yaml       # Main configuration
│   └── environments.yaml # Environment-specific
├── tests/                # Unit tests
├── deployment/           # Docker configs
├── environment.yml       # Conda environment
├── requirements.txt      # Python dependencies
└── README.md
```

## Quick Setup

### Option 1: Using the setup script (Recommended)

```bash
# Make the script executable
chmod +x setup.sh

# Run setup
./setup.sh
```

### Option 2: Manual setup

```bash
# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate vertex-rag

# Install system dependencies (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install -y tesseract-ocr poppler-utils

# macOS
brew install tesseract poppler

# Register Jupyter kernel
python -m ipykernel install --user --name vertex-rag --display-name "Python (vertex-rag)"
```

## Configuration

Update `config/config.yaml` with your GCP settings:

```yaml
gcp:
  project_id: "your-project-id"
  region: "us-central1"
  bucket: "your-bucket-name"

vertex_ai:
  vector_search:
    index_id: "your-index-id"
    endpoint_id: "your-endpoint-id"
```

## Usage

### 1. Streamlit UI (Recommended)

```bash
conda activate vertex-rag
streamlit run src/ui/streamlit_app.py
```

Navigate to `http://localhost:8501`:
- Upload documents (PDF, CSV) or enter URLs
- Click "Process Data"
- Ask questions in the chat interface
- View answers with source citations

### 2. Jupyter Notebook (Original Prototype)

```bash
conda activate vertex-rag
jupyter notebook
```

Open `Multimodal_RAG_with_Gemini,_Vertex_AI_Vector_Search,_and_LangChain.ipynb`

### 3. Programmatic Usage

```python
from src.ingestion.unified_loader import UnifiedDocumentLoader
from src.indexing.document_store import FirestoreDocumentStore
from src.indexing.vector_store import VertexAIVectorStore
from src.retrieval.multi_retriever import MultiSourceRetriever
from src.generation.rag_chain import CitationRAGChain

# Initialize components
loader = UnifiedDocumentLoader(
    project_id="cognel",
    bucket_name="cognel-rag-bucket"
)
docstore = FirestoreDocumentStore(project_id="cognel")
vectorstore = VertexAIVectorStore(
    project_id="cognel",
    region="us-central1",
    index_id="7047370355765149696",
    endpoint_id="4440956051889586176"
)

# Load documents
docs = loader.load_pdf("financial_report.pdf")

# Process and summarize
from src.processing.summarization import TextSummarizer
summarizer = TextSummarizer(project_id="cognel")
summaries = summarizer.summarize_batch([d["page_content"] for d in docs])

# Create retriever and index
retriever = MultiSourceRetriever(
    vectorstore=vectorstore,
    docstore=docstore
)
from langchain_core.documents import Document
retriever.add_documents(
    [Document(**d) for d in docs],
    summaries
)

# Build RAG chain
rag_chain = CitationRAGChain(
    retriever=retriever.as_langchain_retriever(),
    project_id="cognel"
)

# Query
result = rag_chain.invoke_with_citations(
    "What was the revenue in 2021?",
    k=4
)
print(result["answer"])
print(f"Citations: {result['citations']}")
```

## Architecture

### Data Flow

```
Sources (PDF/CSV/Web) → Unified Loader → Processing (Summarize/Chunk)
                                             ↓
                          ┌──────────────────┴───────────────────┐
                          ↓                                      ↓
                    Firestore (Docs)                   Vertex AI (Vectors)
                          ↓                                      ↓
                          └──────────────────┬───────────────────┘
                                             ↓
                                    Multi-Retriever
                                             ↓
                                       Re-ranking
                                             ↓
                                        RAG Chain
                                             ↓
                                    Answer + Citations
```

### Key Components

- **Multi-Vector Retriever**: Searches summaries, retrieves full documents
- **Hybrid Re-ranking**: RRF (30%) + Gemini semantic scoring (70%)
- **Query Router**: Analyzes queries → selects optimal retrieval strategy
- **Citation RAG**: Extracts and formats source references

## Environment Management

```bash
# Activate environment
conda activate vertex-rag

# Deactivate environment
conda deactivate

# Update environment
conda env update -f environment.yml --prune

# Remove environment
conda env remove -n vertex-rag

# Export current environment
conda env export > environment.yml
```

## Troubleshooting

### Tesseract Not Found

```bash
# Ubuntu/Debian
sudo apt-get install -y tesseract-ocr

# macOS
brew install tesseract

# Verify
tesseract --version
```

### Poppler not found

```bash
# Linux
sudo apt-get install -y poppler-utils

# macOS
brew install poppler

# Check
pdftoppm -v
```

### Package Installation Issues

```bash
conda activate vertex-rag
pip install --upgrade pip
pip install "unstructured[pdf]" --no-cache-dir
```

### Jupyter kernel not showing

```bash
conda activate vertex-rag
python -m ipykernel install --user --name vertex-rag --display-name "Python (vertex-rag)" --force
```

## Project Structure

```
Multi-Source-RAG/
├── environment.yml                          # Conda environment specification
├── requirements.txt                         # Python package requirements
├── setup.sh                                 # Automated setup script
├── README.md                                # This file
├── Multimodal_RAG_with_Gemini...ipynb      # Main notebook
└── data/                                    # Downloaded data (created automatically)
```

## Features

- **Multimodal document processing**: Extract text, tables, and images from PDFs
- **Semantic search**: Vector-based search using Vertex AI Vector Search
- **Image understanding**: Gemini analyzes charts, graphs, and visual data
- **Financial analysis**: Q&A over financial documents with both text and images

## License

Apache License 2.0
