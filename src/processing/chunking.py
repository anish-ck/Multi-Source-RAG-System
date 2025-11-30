"""Text chunking utilities for optimal token sizes."""

from typing import List
from langchain_text_splitters import CharacterTextSplitter


class DocumentChunker:
    """
    Chunk documents to specific token sizes using tiktoken.
    
    Ensures chunks fit within embedding model token limits
    while maintaining semantic coherence.
    """
    
    def __init__(
        self,
        chunk_size: int = 10000,
        chunk_overlap: int = 0,
        separator: str = " "
    ):
        """
        Initialize document chunker.
        
        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
            separator: Text separator for splitting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        
        self.splitter = CharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separator=self.separator
        )
    
    def chunk_texts(self, texts: List[str]) -> List[str]:
        """
        Chunk list of texts to token limits.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of chunked text strings
        """
        # Join all texts
        joined_texts = self.separator.join(texts)
        
        # Split into chunks
        chunks = self.splitter.split_text(joined_texts)
        
        return chunks
    
    def chunk_single_text(self, text: str) -> List[str]:
        """
        Chunk a single text document.
        
        Args:
            text: Text string to chunk
            
        Returns:
            List of text chunks
        """
        return self.splitter.split_text(text)
