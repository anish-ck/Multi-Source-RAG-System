"""Metadata extraction and tagging utilities."""

from typing import List, Dict, Any, Optional
import re
from datetime import datetime


class MetadataExtractor:
    """Extract and enrich metadata from documents."""
    
    def __init__(self):
        """Initialize metadata extractor."""
        pass
    
    def extract_metadata(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract and enrich metadata for documents.
        
        Args:
            documents: List of documents
            
        Returns:
            Documents with enriched metadata
        """
        enriched_docs = []
        
        for doc in documents:
            metadata = doc.get("metadata", {})
            content = doc.get("content", "")
            
            # Add basic statistics
            metadata["content_length"] = len(content)
            metadata["word_count"] = len(content.split())
            metadata["char_count"] = len(content)
            
            # Add timestamp
            metadata["processed_at"] = datetime.utcnow().isoformat()
            
            # Extract entities (basic)
            entities = self._extract_entities(content)
            if entities:
                metadata["entities"] = entities
            
            # Extract keywords
            keywords = self._extract_keywords(content)
            if keywords:
                metadata["keywords"] = keywords[:10]  # Top 10 keywords
            
            # Detect language (simple heuristic)
            metadata["language"] = self._detect_language(content)
            
            enriched_doc = {
                "content": content,
                "metadata": metadata
            }
            enriched_docs.append(enriched_doc)
        
        return enriched_docs
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities (basic pattern matching).
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entity types and values
        """
        entities = {}
        
        # Extract emails
        emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)
        if emails:
            entities["emails"] = list(set(emails))[:5]
        
        # Extract phone numbers (US format)
        phones = re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text)
        if phones:
            entities["phones"] = list(set(phones))[:5]
        
        # Extract URLs
        urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
        if urls:
            entities["urls"] = list(set(urls))[:5]
        
        # Extract dates (simple patterns)
        dates = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', text)
        if dates:
            entities["dates"] = list(set(dates))[:5]
        
        # Extract monetary amounts
        amounts = re.findall(r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?', text)
        if amounts:
            entities["monetary_amounts"] = list(set(amounts))[:5]
        
        return entities
    
    def _extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extract important keywords (simple frequency-based).
        
        Args:
            text: Input text
            top_n: Number of top keywords to return
            
        Returns:
            List of keywords
        """
        # Simple keyword extraction based on frequency
        # Remove common words
        stopwords = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 
            'from', 'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 
            'that', 'the', 'to', 'was', 'will', 'with', 'this', 'they',
            'we', 'can', 'or', 'but', 'not', 'have', 'had', 'been'
        }
        
        # Extract words
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        
        # Filter stopwords and count frequency
        word_freq = {}
        for word in words:
            if word not in stopwords and len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Sort by frequency
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        return [word for word, freq in sorted_words[:top_n]]
    
    def _detect_language(self, text: str) -> str:
        """
        Detect language (simple heuristic).
        
        Args:
            text: Input text
            
        Returns:
            Language code (default: 'en')
        """
        # Simple heuristic: check for common English words
        common_english_words = ['the', 'is', 'and', 'to', 'of', 'a', 'in']
        
        text_lower = text.lower()
        english_count = sum(1 for word in common_english_words if word in text_lower)
        
        # If we find several common English words, assume English
        if english_count >= 3:
            return 'en'
        
        return 'unknown'
    
    def add_custom_metadata(
        self, 
        documents: List[Dict[str, Any]], 
        custom_fields: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Add custom metadata fields to documents.
        
        Args:
            documents: List of documents
            custom_fields: Dictionary of custom metadata to add
            
        Returns:
            Documents with custom metadata
        """
        for doc in documents:
            if "metadata" not in doc:
                doc["metadata"] = {}
            
            doc["metadata"].update(custom_fields)
        
        return documents
    
    def create_document_id(self, doc: Dict[str, Any]) -> str:
        """
        Create a unique document ID.
        
        Args:
            doc: Document dictionary
            
        Returns:
            Unique document ID
        """
        import hashlib
        
        # Create ID from content hash and metadata
        content = doc.get("content", "")
        source = doc.get("metadata", {}).get("source", "unknown")
        
        # Combine content and source for unique ID
        id_string = f"{source}_{content[:100]}"
        
        return hashlib.sha256(id_string.encode()).hexdigest()[:16]
