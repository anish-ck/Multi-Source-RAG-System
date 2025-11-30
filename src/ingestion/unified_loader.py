"""Unified document loader orchestrating all data sources with Cloud Storage integration."""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from google.cloud import storage
from langchain_core.documents import Document

from .pdf_loader import PDFLoader
from .csv_loader import CSVLoader, BigQueryLoader
from .web_scraper import WebScraper, AsyncWebScraper


class UnifiedDocumentLoader:
    """
    Unified loader that orchestrates multiple data sources.
    
    Supports:
    - PDF files (local or Cloud Storage)
    - CSV files (local or Cloud Storage)
    - BigQuery tables
    - Web URLs
    
    Integrates with Google Cloud Storage for file management.
    """
    
    def __init__(
        self,
        project_id: str,
        bucket_name: Optional[str] = None,
        temp_dir: str = "/tmp/rag_documents"
    ):
        """
        Initialize unified loader.
        
        Args:
            project_id: GCP project ID
            bucket_name: Cloud Storage bucket name for staging
            temp_dir: Local temporary directory for downloads
        """
        self.project_id = project_id
        self.bucket_name = bucket_name
        self.temp_dir = temp_dir
        
        # Initialize Cloud Storage client if bucket provided
        self.storage_client = None
        self.bucket = None
        if bucket_name:
            self.storage_client = storage.Client(project=project_id)
            self.bucket = self.storage_client.bucket(bucket_name)
        
        # Ensure temp directory exists
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
    
    def _download_from_gcs(self, gcs_path: str) -> str:
        """
        Download file from Cloud Storage to local temp directory.
        
        Args:
            gcs_path: GCS path (gs://bucket/path/to/file)
            
        Returns:
            Local file path
        """
        if not gcs_path.startswith("gs://"):
            return gcs_path  # Already local
        
        # Parse GCS path
        path_parts = gcs_path.replace("gs://", "").split("/", 1)
        bucket_name = path_parts[0]
        blob_path = path_parts[1] if len(path_parts) > 1 else ""
        
        # Download file
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        
        local_path = os.path.join(self.temp_dir, Path(blob_path).name)
        blob.download_to_filename(local_path)
        
        return local_path
    
    def _upload_to_gcs(self, local_path: str, gcs_path: str) -> str:
        """
        Upload local file to Cloud Storage.
        
        Args:
            local_path: Local file path
            gcs_path: Destination GCS path (gs://bucket/path/to/file)
            
        Returns:
            GCS URI
        """
        if not self.storage_client:
            raise ValueError("GCS bucket not configured")
        
        # Parse GCS path
        path_parts = gcs_path.replace("gs://", "").split("/", 1)
        bucket_name = path_parts[0]
        blob_path = path_parts[1] if len(path_parts) > 1 else Path(local_path).name
        
        # Upload file
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
        
        return f"gs://{bucket_name}/{blob_path}"
    
    def load_pdf(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        **loader_kwargs
    ) -> List[Document]:
        """
        Load PDF from local path or Cloud Storage.
        
        Args:
            file_path: Local path or gs:// URI
            metadata: Additional metadata
            **loader_kwargs: Additional arguments for PDFLoader
            
        Returns:
            List of Document objects
        """
        # Download from GCS if needed
        local_path = self._download_from_gcs(file_path)
        
        # Load PDF
        loader = PDFLoader(**loader_kwargs)
        documents = loader.load_as_documents(local_path, metadata=metadata)
        
        return documents
    
    def load_csv(
        self,
        file_path: str,
        content_columns: Optional[List[str]] = None,
        metadata_columns: Optional[List[str]] = None,
        **loader_kwargs
    ) -> List[Document]:
        """
        Load CSV from local path or Cloud Storage.
        
        Args:
            file_path: Local path or gs:// URI
            content_columns: Columns to use as content
            metadata_columns: Columns to include as metadata
            **loader_kwargs: Additional arguments for CSVLoader
            
        Returns:
            List of Document objects
        """
        # Download from GCS if needed
        local_path = self._download_from_gcs(file_path)
        
        # Load CSV
        loader = CSVLoader(
            local_path,
            content_columns=content_columns,
            metadata_columns=metadata_columns,
            **loader_kwargs
        )
        documents = loader.load()
        
        return documents
    
    def load_bigquery(
        self,
        dataset_id: Optional[str] = None,
        table_id: Optional[str] = None,
        query: Optional[str] = None,
        content_columns: Optional[List[str]] = None,
        metadata_columns: Optional[List[str]] = None
    ) -> List[Document]:
        """
        Load data from BigQuery.
        
        Args:
            dataset_id: BigQuery dataset ID
            table_id: BigQuery table ID
            query: Custom SQL query
            content_columns: Columns to use as content
            metadata_columns: Columns to include as metadata
            
        Returns:
            List of Document objects
        """
        loader = BigQueryLoader(
            project_id=self.project_id,
            dataset_id=dataset_id,
            table_id=table_id,
            query=query,
            content_columns=content_columns,
            metadata_columns=metadata_columns
        )
        documents = loader.load()
        
        return documents
    
    def load_web(
        self,
        urls: Union[str, List[str]],
        content_selector: Optional[str] = None,
        remove_selectors: Optional[List[str]] = None,
        use_async: bool = False,
        **scraper_kwargs
    ) -> List[Document]:
        """
        Load content from web URLs.
        
        Args:
            urls: Single URL or list of URLs
            content_selector: CSS selector for main content
            remove_selectors: CSS selectors for elements to remove
            use_async: Whether to use async scraping
            **scraper_kwargs: Additional arguments for WebScraper
            
        Returns:
            List of Document objects
        """
        if isinstance(urls, str):
            urls = [urls]
        
        if use_async:
            import asyncio
            scraper = AsyncWebScraper(**scraper_kwargs)
            documents = asyncio.run(
                scraper.scrape_urls_async(urls, content_selector, remove_selectors)
            )
        else:
            scraper = WebScraper(**scraper_kwargs)
            documents = scraper.scrape_urls(urls, content_selector, remove_selectors)
        
        return documents
    
    def load_from_config(self, config: Dict[str, Any]) -> List[Document]:
        """
        Load documents based on configuration dictionary.
        
        Args:
            config: Configuration with source type and parameters
                {
                    "source_type": "pdf|csv|bigquery|web",
                    "path": "...",  # for pdf/csv
                    "urls": [...],  # for web
                    "query": "...", # for bigquery
                    ...
                }
                
        Returns:
            List of Document objects
        """
        source_type = config.get("source_type")
        
        if source_type == "pdf":
            return self.load_pdf(
                config["path"],
                metadata=config.get("metadata"),
                **config.get("loader_kwargs", {})
            )
        
        elif source_type == "csv":
            return self.load_csv(
                config["path"],
                content_columns=config.get("content_columns"),
                metadata_columns=config.get("metadata_columns"),
                **config.get("loader_kwargs", {})
            )
        
        elif source_type == "bigquery":
            return self.load_bigquery(
                dataset_id=config.get("dataset_id"),
                table_id=config.get("table_id"),
                query=config.get("query"),
                content_columns=config.get("content_columns"),
                metadata_columns=config.get("metadata_columns")
            )
        
        elif source_type == "web":
            return self.load_web(
                config["urls"],
                content_selector=config.get("content_selector"),
                remove_selectors=config.get("remove_selectors"),
                use_async=config.get("use_async", False),
                **config.get("scraper_kwargs", {})
            )
        
        else:
            raise ValueError(f"Unsupported source type: {source_type}")
    
    def load_batch(self, configs: List[Dict[str, Any]]) -> List[Document]:
        """
        Load documents from multiple sources.
        
        Args:
            configs: List of configuration dictionaries
            
        Returns:
            Combined list of Document objects
        """
        all_documents = []
        
        for config in configs:
            try:
                documents = self.load_from_config(config)
                all_documents.extend(documents)
            except Exception as e:
                print(f"Error loading from {config.get('source_type', 'unknown')}: {e}")
                continue
        
        return all_documents
