"""Text cleaning and preprocessing utilities."""

import re
from typing import List, Dict, Any


class TextCleaner:
    """Clean and normalize text content."""
    
    def __init__(self):
        """Initialize text cleaner."""
        pass
    
    def clean_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Clean a list of documents.
        
        Args:
            documents: List of documents with 'content' key
            
        Returns:
            List of documents with cleaned content
        """
        cleaned_docs = []
        
        for doc in documents:
            cleaned_content = self.clean_text(doc["content"])
            
            if cleaned_content.strip():  # Only keep non-empty documents
                cleaned_doc = {
                    **doc,
                    "content": cleaned_content
                }
                cleaned_docs.append(cleaned_doc)
        
        return cleaned_docs
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove special characters (keep basic punctuation)
        text = re.sub(r'[^\w\s.,!?;:()\-\'\"]+', ' ', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        # Remove URLs (optional - comment out if you want to keep them)
        # text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses (optional)
        # text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
        
        # Fix common OCR errors (if dealing with scanned PDFs)
        text = self._fix_common_errors(text)
        
        # Normalize spacing around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        text = re.sub(r'([.,!?;:])\s*', r'\1 ', text)
        
        # Trim
        text = text.strip()
        
        return text
    
    def _fix_common_errors(self, text: str) -> str:
        """
        Fix common OCR and formatting errors.
        
        Args:
            text: Text with potential errors
            
        Returns:
            Text with corrections
        """
        # Fix common OCR mistakes
        corrections = {
            r'\bwith\s+in\b': 'within',
            r'\bto\s+day\b': 'today',
            r'\bto\s+night\b': 'tonight',
            r'\bany\s+thing\b': 'anything',
            r'\bsome\s+thing\b': 'something',
            r'\bno\s+one\b': 'no one',  # Keep this as two words
        }
        
        for pattern, replacement in corrections.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def remove_stopwords(self, text: str, language: str = 'english') -> str:
        """
        Remove common stopwords (optional - use carefully).
        
        Args:
            text: Input text
            language: Language for stopwords
            
        Returns:
            Text with stopwords removed
        """
        # Basic English stopwords
        stopwords = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 
            'from', 'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 
            'that', 'the', 'to', 'was', 'will', 'with'
        }
        
        words = text.split()
        filtered_words = [w for w in words if w.lower() not in stopwords]
        
        return ' '.join(filtered_words)
    
    def normalize_unicode(self, text: str) -> str:
        """
        Normalize unicode characters.
        
        Args:
            text: Text with unicode characters
            
        Returns:
            Normalized text
        """
        import unicodedata
        
        # Normalize to NFC form
        text = unicodedata.normalize('NFC', text)
        
        return text
    
    def truncate_text(self, text: str, max_length: int = 1000) -> str:
        """
        Truncate text to maximum length.
        
        Args:
            text: Input text
            max_length: Maximum length in characters
            
        Returns:
            Truncated text
        """
        if len(text) <= max_length:
            return text
        
        # Try to truncate at sentence boundary
        truncated = text[:max_length]
        last_period = truncated.rfind('.')
        
        if last_period > max_length * 0.7:  # If we can keep most of the text
            return truncated[:last_period + 1]
        
        return truncated + '...'
