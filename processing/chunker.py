"""Text chunking utilities for document processing."""

from typing import List, Dict, Any
from config.settings import settings
import re


class TextChunker:
    """Chunk text into smaller pieces for processing."""
    
    def __init__(
        self, 
        chunk_size: int = None, 
        chunk_overlap: int = None,
        separators: List[str] = None
    ):
        """
        Initialize text chunker.
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Overlap between chunks
            separators: List of separators to split on (in order of priority)
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk a list of documents.
        
        Args:
            documents: List of documents with 'content' and 'metadata' keys
            
        Returns:
            List of chunked documents with updated metadata
        """
        chunked_docs = []
        
        for doc in documents:
            chunks = self.chunk_text(doc["content"])
            
            for i, chunk in enumerate(chunks):
                chunked_doc = {
                    "content": chunk,
                    "metadata": {
                        **doc["metadata"],
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                    }
                }
                chunked_docs.append(chunked_doc)
        
        return chunked_docs
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Chunk a single text into smaller pieces.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        # Split text by separators (hierarchical)
        splits = self._split_text(text)
        
        for split in splits:
            # If adding this split exceeds chunk size
            if len(current_chunk) + len(split) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    
                    # Start new chunk with overlap
                    if self.chunk_overlap > 0:
                        overlap_text = current_chunk[-self.chunk_overlap:]
                        current_chunk = overlap_text + split
                    else:
                        current_chunk = split
                else:
                    # Split is larger than chunk_size, force split
                    current_chunk = split[:self.chunk_size]
                    chunks.append(current_chunk)
                    current_chunk = split[self.chunk_size:]
            else:
                current_chunk += split
        
        # Add remaining chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return [c for c in chunks if c.strip()]  # Remove empty chunks
    
    def _split_text(self, text: str) -> List[str]:
        """
        Split text using hierarchical separators.
        
        Args:
            text: Text to split
            
        Returns:
            List of text segments
        """
        # Try separators in order
        for separator in self.separators:
            if separator == "":
                # Character-level split as fallback
                return list(text)
            
            if separator in text:
                splits = text.split(separator)
                # Re-add separator to maintain context
                result = []
                for i, split in enumerate(splits):
                    if i < len(splits) - 1:
                        result.append(split + separator)
                    else:
                        result.append(split)
                return result
        
        return [text]
    
    def create_sentence_windows(
        self, 
        documents: List[Dict[str, Any]], 
        window_size: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Create sentence windows for sentence-window retrieval.
        
        Args:
            documents: List of documents
            window_size: Number of sentences per window
            
        Returns:
            List of sentence window documents
        """
        windowed_docs = []
        
        for doc in documents:
            sentences = self._split_into_sentences(doc["content"])
            
            for i in range(len(sentences)):
                # Create window around current sentence
                start_idx = max(0, i - window_size // 2)
                end_idx = min(len(sentences), i + window_size // 2 + 1)
                
                window_sentences = sentences[start_idx:end_idx]
                window_text = " ".join(window_sentences)
                
                windowed_doc = {
                    "content": window_text,
                    "metadata": {
                        **doc["metadata"],
                        "window_index": i,
                        "window_size": len(window_sentences),
                        "center_sentence": sentences[i],
                    }
                }
                windowed_docs.append(windowed_doc)
        
        return windowed_docs
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        # Simple sentence splitting (can be improved with NLTK/spaCy)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
