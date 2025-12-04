# Multi-Source RAG System Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     STREAMLIT WEB INTERFACE                      │
│  (File Upload • Query Input • Chat Interface • Source Display)  │
└───────────────┬─────────────────────────────────┬───────────────┘
                │                                 │
                ▼                                 ▼
┌───────────────────────────────┐   ┌──────────────────────────┐
│   DOCUMENT INGESTION (1-2)    │   │   QUERY PIPELINE (6-10)  │
├───────────────────────────────┤   ├──────────────────────────┤
│ • PDF Loader (PyPDF)          │   │ • Query Embedding        │
│ • Web Scraper (BeautifulSoup) │   │ • Multi-Retrieval        │
│ • CSV Loader (Pandas)         │   │ • Re-ranking (RRF)       │
└───────────┬───────────────────┘   │ • Answer Generation      │
            │                        └──────────────────────────┘
            ▼
┌───────────────────────────────┐
│    PROCESSING PIPELINE (3-4)  │
├───────────────────────────────┤
│ • Text Cleaning               │
│ • Chunking (512 chars)        │
│ • Metadata Extraction         │
└───────────┬───────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────┐
│                    STORAGE LAYER (3)                           │
├───────────────────────────────┬───────────────────────────────┤
│   FIRESTORE DATABASE          │   GOOGLE CLOUD STORAGE        │
│   • documents collection      │   • Raw file uploads          │
│   • chunks collection         │   • Backup storage            │
│   • metadata collection       │   • Index data                │
└───────────────────────────────┴───────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────┐
│                    INDEXING LAYER (5)                          │
├───────────────────────────────┬───────────────────────────────┤
│   VERTEX AI VECTOR SEARCH     │   KNOWLEDGE GRAPH INDEX       │
│   • text-embedding-005        │   • NetworkX graph            │
│   • 768-dimensional vectors   │   • Entity relationships      │
│   • Tree-AH algorithm         │   • Graph traversal           │
└───────────────────────────────┴───────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────┐
│                  RETRIEVAL LAYER (6)                           │
├───────────────────────────────┬───────────────────────────────┤
│   VECTOR RETRIEVER            │   SENTENCE WINDOW RETRIEVER   │
│   • Cosine similarity         │   • Context expansion         │
│   • Top-K selection           │   • Window size: 3            │
├───────────────────────────────┴───────────────────────────────┤
│   GRAPH RETRIEVER                                              │
│   • Entity-based search                                        │
│   • Relationship traversal                                     │
└───────────────────────────────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────┐
│                   RE-RANKING LAYER (7)                         │
├───────────────────────────────────────────────────────────────┤
│   • Reciprocal Rank Fusion (RRF)                              │
│   • Semantic scoring with Gemini                              │
│   • Context fusion                                             │
└───────────────────────────────────────────────────────────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────┐
│              GENERATION LAYER (9-10)                           │
├───────────────────────────────────────────────────────────────┤
│   GEMINI 2.0 FLASH                                            │
│   • Answer generation with citations                           │
│   • Source attribution                                         │
│   • Confidence estimation                                      │
└───────────────────────────────────────────────────────────────┘
```

## Data Flow

### Document Ingestion Flow

```
Upload → Load → Clean → Chunk → Extract Metadata → Store Firestore
                                                   ↓
                                            Generate Embeddings
                                                   ↓
                                            Index in Vector Search
                                                   ↓
                                            Build Knowledge Graph
```

### Query Flow

```
User Query → Generate Query Embedding
                    ↓
        ┌───────────┴───────────┬──────────────┐
        ▼                       ▼              ▼
  Vector Search        Sentence Window    Graph Search
        │                       │              │
        └───────────┬───────────┴──────────────┘
                    ▼
          Merge Results (RRF)
                    ↓
          Re-rank with Gemini
                    ↓
          Top-K Contexts
                    ↓
          Generate Answer
                    ↓
          Format with Citations
                    ↓
          Display to User
```

## Component Details

### 1. Ingestion Module
- **PDFLoader**: Extract text from PDFs with page metadata
- **WebLoader**: Scrape web content with HTML parsing
- **CSVLoader**: Process structured data from CSV/Excel

### 2. Processing Module
- **TextCleaner**: Remove noise, normalize text
- **TextChunker**: Split into 512-char chunks with 50-char overlap
- **MetadataExtractor**: Extract entities, keywords, dates

### 3. Storage Module
- **FirestoreManager**: Document and chunk storage
- **GCSManager**: File uploads and raw storage

### 4. Indexing Module
- **VertexAIVectorIndex**: Embedding generation and vector search
- **GraphIndex**: Knowledge graph construction and traversal

### 5. Retrieval Module
- **VectorRetriever**: Similarity-based retrieval
- **SentenceWindowRetriever**: Context-aware retrieval
- **GraphRetriever**: Entity and relationship-based retrieval

### 6. Re-ranking Module
- **SemanticReranker**: RRF and Gemini-based re-ranking

### 7. Generation Module
- **GeminiGenerator**: Answer generation with citations

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Backend | Python 3.11+ |
| Vector DB | Vertex AI Vector Search |
| Document DB | Firestore |
| Storage | Google Cloud Storage |
| Embeddings | text-embedding-005 |
| LLM | Gemini 2.0 Flash |
| Graph | NetworkX |
| Deployment | Cloud Run |

## Scalability

- **Documents**: Scales to millions with Vector Search
- **Queries**: Auto-scaling with Cloud Run
- **Storage**: Unlimited with GCS and Firestore
- **Concurrent Users**: 1000+ with Cloud Run

## Performance

- **Query Latency**: 2-5 seconds end-to-end
- **Embedding Generation**: 100ms per chunk
- **Vector Search**: <100ms for 10-NN
- **LLM Generation**: 1-3 seconds

## Security

- **Authentication**: Application Default Credentials
- **Authorization**: IAM roles and permissions
- **Encryption**: Data encrypted at rest and in transit
- **Network**: VPC-compatible for production
