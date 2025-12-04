"""PDF document loader with text extraction and metadata."""

import io
from typing import List, Dict, Any
from pypdf import PdfReader
from google.cloud import storage
from config.settings import settings


class PDFLoader:
    """Load and extract text from PDF documents."""
    
    def __init__(self):
        """Initialize PDF loader with GCS client."""
        self.gcs_client = storage.Client(project=settings.gcp_project_id)
        self.bucket = self.gcs_client.bucket(settings.gcs_bucket)
    
    def load_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load PDF from local file path.
        
        Args:
            file_path: Path to local PDF file
            
        Returns:
            List of document chunks with metadata
        """
        try:
            with open(file_path, 'rb') as f:
                return self._extract_text(f, source=file_path)
        except Exception as e:
            raise Exception(f"Error loading PDF from {file_path}: {str(e)}")
    
    def load_from_bytes(self, pdf_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        """
        Load PDF from bytes (e.g., uploaded file).
        
        Args:
            pdf_bytes: PDF file content as bytes
            filename: Original filename for metadata
            
        Returns:
            List of document chunks with metadata
        """
        try:
            pdf_stream = io.BytesIO(pdf_bytes)
            return self._extract_text(pdf_stream, source=filename)
        except Exception as e:
            raise Exception(f"Error loading PDF from bytes: {str(e)}")
    
    def load_from_gcs(self, blob_name: str) -> List[Dict[str, Any]]:
        """
        Load PDF from Google Cloud Storage.
        
        Args:
            blob_name: Name of the blob in GCS bucket
            
        Returns:
            List of document chunks with metadata
        """
        try:
            blob = self.bucket.blob(blob_name)
            pdf_bytes = blob.download_as_bytes()
            pdf_stream = io.BytesIO(pdf_bytes)
            return self._extract_text(pdf_stream, source=f"gs://{settings.gcs_bucket}/{blob_name}")
        except Exception as e:
            raise Exception(f"Error loading PDF from GCS: {str(e)}")
    
    def _extract_text(self, pdf_stream, source: str) -> List[Dict[str, Any]]:
        """
        Extract text and metadata from PDF stream.
        
        Args:
            pdf_stream: File-like object containing PDF data
            source: Source identifier for metadata
            
        Returns:
            List of document chunks with metadata
        """
        documents = []
        
        try:
            reader = PdfReader(pdf_stream)
            
            # Extract metadata
            metadata = {
                "source": source,
                "source_type": "pdf",
                "total_pages": len(reader.pages),
            }
            
            # Add PDF metadata if available
            if reader.metadata:
                metadata.update({
                    "title": reader.metadata.get("/Title", ""),
                    "author": reader.metadata.get("/Author", ""),
                    "subject": reader.metadata.get("/Subject", ""),
                    "creator": reader.metadata.get("/Creator", ""),
                })
            
            # Extract text from each page
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                
                if text.strip():  # Only add non-empty pages
                    doc = {
                        "content": text,
                        "metadata": {
                            **metadata,
                            "page_number": page_num,
                        }
                    }
                    documents.append(doc)
            
            return documents
            
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def upload_to_gcs(self, file_path: str, blob_name: str = None) -> str:
        """
        Upload PDF to Google Cloud Storage.
        
        Args:
            file_path: Local path to PDF file
            blob_name: Optional custom blob name (defaults to filename)
            
        Returns:
            GCS URI of uploaded file
        """
        try:
            if blob_name is None:
                blob_name = file_path.split("/")[-1]
            
            blob = self.bucket.blob(blob_name)
            blob.upload_from_filename(file_path)
            
            return f"gs://{settings.gcs_bucket}/{blob_name}"
            
        except Exception as e:
            raise Exception(f"Error uploading to GCS: {str(e)}")
