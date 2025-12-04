"""Unit tests for the RAG system components."""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from processing.chunker import TextChunker
from processing.cleaner import TextCleaner
from processing.metadata import MetadataExtractor


class TestTextChunker:
    """Test text chunking functionality."""
    
    def test_basic_chunking(self):
        """Test basic text chunking."""
        chunker = TextChunker(chunk_size=50, chunk_overlap=10)
        
        text = "This is a test. " * 10  # Create long text
        chunks = chunker.chunk_text(text)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 60 for chunk in chunks)  # Allow some margin
    
    def test_chunk_documents(self):
        """Test document chunking."""
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        
        documents = [
            {
                "content": "This is a test document. " * 20,
                "metadata": {"source": "test.txt"}
            }
        ]
        
        chunked = chunker.chunk_documents(documents)
        
        assert len(chunked) > 1
        assert all("chunk_index" in doc["metadata"] for doc in chunked)


class TestTextCleaner:
    """Test text cleaning functionality."""
    
    def test_clean_text(self):
        """Test basic text cleaning."""
        cleaner = TextCleaner()
        
        dirty_text = "This   is  a    test.  With   extra   spaces."
        clean_text = cleaner.clean_text(dirty_text)
        
        assert "  " not in clean_text  # No double spaces
        assert clean_text.strip() == clean_text  # No leading/trailing spaces
    
    def test_clean_documents(self):
        """Test document cleaning."""
        cleaner = TextCleaner()
        
        documents = [
            {"content": "  Dirty   text  ", "metadata": {}},
            {"content": "Another   document  ", "metadata": {}}
        ]
        
        cleaned = cleaner.clean_documents(documents)
        
        assert len(cleaned) == 2
        assert all(doc["content"].strip() == doc["content"] for doc in cleaned)


class TestMetadataExtractor:
    """Test metadata extraction."""
    
    def test_extract_metadata(self):
        """Test metadata extraction."""
        extractor = MetadataExtractor()
        
        documents = [{
            "content": "This is a test document with some content.",
            "metadata": {"source": "test.txt"}
        }]
        
        enriched = extractor.extract_metadata(documents)
        
        assert "content_length" in enriched[0]["metadata"]
        assert "word_count" in enriched[0]["metadata"]
        assert enriched[0]["metadata"]["word_count"] > 0
    
    def test_create_document_id(self):
        """Test document ID creation."""
        extractor = MetadataExtractor()
        
        doc = {
            "content": "Test content",
            "metadata": {"source": "test.txt"}
        }
        
        doc_id = extractor.create_document_id(doc)
        
        assert isinstance(doc_id, str)
        assert len(doc_id) == 16  # SHA256 hash truncated to 16 chars


def test_imports():
    """Test that all modules can be imported."""
    from ingestion import PDFLoader, WebLoader, CSVLoader
    from storage import FirestoreManager, GCSManager
    from indexing import VertexAIVectorIndex, GraphIndex
    from retrieval import VectorRetriever, SentenceWindowRetriever, GraphRetriever
    from reranking import SemanticReranker
    from generation import GeminiGenerator
    
    assert PDFLoader is not None
    assert WebLoader is not None
    assert CSVLoader is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
