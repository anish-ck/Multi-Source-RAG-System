"""Example usage of the RAG system components."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion import PDFLoader, WebLoader
from processing import TextChunker, TextCleaner, MetadataExtractor
from storage import FirestoreManager
from indexing import VertexAIVectorIndex
from retrieval import VectorRetriever
from generation import GeminiGenerator


def example_pdf_ingestion():
    """Example: Load and process a PDF document."""
    print("\n=== PDF Ingestion Example ===\n")
    
    # Initialize components
    pdf_loader = PDFLoader()
    cleaner = TextCleaner()
    chunker = TextChunker()
    
    # Load PDF (replace with your file path)
    # documents = pdf_loader.load_from_file("path/to/your/document.pdf")
    
    # For demo, create a sample document
    documents = [{
        "content": "This is a sample document about machine learning. Machine learning is a subset of artificial intelligence.",
        "metadata": {"source": "sample.pdf", "source_type": "pdf"}
    }]
    
    # Clean and chunk
    cleaned_docs = cleaner.clean_documents(documents)
    chunked_docs = chunker.chunk_documents(cleaned_docs)
    
    print(f"Loaded {len(documents)} documents")
    print(f"Created {len(chunked_docs)} chunks")
    print(f"\nFirst chunk: {chunked_docs[0]['content'][:200]}...")


def example_web_ingestion():
    """Example: Scrape and process web content."""
    print("\n=== Web Scraping Example ===\n")
    
    # Initialize components
    web_loader = WebLoader()
    
    # Load from URL (use a real URL)
    # documents = web_loader.load_from_url("https://example.com")
    
    print("Web scraping example (use a real URL in production)")
    # print(f"Loaded {len(documents)} documents from web")


def example_vector_search():
    """Example: Generate embeddings and perform vector search."""
    print("\n=== Vector Search Example ===\n")
    
    # Initialize
    vector_index = VertexAIVectorIndex()
    
    # Sample texts
    texts = [
        "Python is a programming language",
        "Machine learning uses algorithms to learn patterns",
        "Cloud computing provides on-demand resources"
    ]
    
    # Generate embeddings
    print("Generating embeddings...")
    embeddings = vector_index.generate_embeddings(texts)
    
    print(f"Generated {len(embeddings)} embeddings")
    print(f"Embedding dimension: {len(embeddings[0])}")
    
    # Generate query embedding
    query = "What is machine learning?"
    query_embedding = vector_index.generate_query_embedding(query)
    
    print(f"\nQuery: {query}")
    print(f"Query embedding dimension: {len(query_embedding)}")


def example_rag_pipeline():
    """Example: Full RAG pipeline - retrieve and generate."""
    print("\n=== Full RAG Pipeline Example ===\n")
    
    # Initialize components
    retriever = VectorRetriever()
    generator = GeminiGenerator()
    
    # Sample query
    query = "What are the benefits of cloud computing?"
    
    print(f"Query: {query}\n")
    
    # Retrieve documents (this will fail if no documents are indexed)
    # In production, you would have documents already indexed
    print("Note: This example requires documents to be indexed first")
    print("Run the Streamlit app to upload and index documents")
    
    # Example of what the pipeline would do:
    print("\nRAG Pipeline Steps:")
    print("1. Generate query embedding")
    print("2. Search vector index for similar documents")
    print("3. Retrieve top-k documents from Firestore")
    print("4. Re-rank documents by relevance")
    print("5. Generate answer with citations using Gemini")


def example_firestore_operations():
    """Example: Firestore storage operations."""
    print("\n=== Firestore Operations Example ===\n")
    
    # Initialize
    firestore = FirestoreManager()
    
    # Sample document
    doc = {
        "content": "Sample document content about cloud computing",
        "metadata": {
            "source": "example.txt",
            "source_type": "text"
        }
    }
    
    # Store document
    doc_id = "example_doc_1"
    print(f"Storing document with ID: {doc_id}")
    # firestore.store_document(doc_id, doc)
    
    # Retrieve document
    # retrieved = firestore.get_document(doc_id)
    # print(f"Retrieved: {retrieved['content'][:100]}...")
    
    print("\nNote: Uncomment the code above to actually store/retrieve from Firestore")


def main():
    """Run all examples."""
    print("=" * 60)
    print("Multi-Source RAG System - Usage Examples")
    print("=" * 60)
    
    try:
        example_pdf_ingestion()
        example_web_ingestion()
        example_vector_search()
        example_firestore_operations()
        example_rag_pipeline()
        
        print("\n" + "=" * 60)
        print("Examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError running examples: {str(e)}")
        print("\nMake sure you have:")
        print("1. Configured .env with your GCP credentials")
        print("2. Authenticated with gcloud")
        print("3. Enabled required APIs")


if __name__ == "__main__":
    main()
