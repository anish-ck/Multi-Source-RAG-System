"""CSV and BigQuery data loader for structured data ingestion."""

import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path
from google.cloud import bigquery
from langchain_core.documents import Document


class CSVLoader:
    """
    Load CSV files and convert to documents.
    
    Supports both local CSV files and Cloud Storage paths.
    """
    
    def __init__(
        self,
        file_path: str,
        content_columns: List[str] = None,
        metadata_columns: List[str] = None,
        encoding: str = "utf-8"
    ):
        """
        Initialize CSV loader.
        
        Args:
            file_path: Path to CSV file (local or gs://)
            content_columns: Columns to use as document content
            metadata_columns: Columns to include as metadata
            encoding: File encoding
        """
        self.file_path = file_path
        self.content_columns = content_columns
        self.metadata_columns = metadata_columns
        self.encoding = encoding
    
    def load(self) -> List[Document]:
        """
        Load CSV and convert to LangChain documents.
        
        Returns:
            List of Document objects
        """
        # Read CSV
        df = pd.read_csv(self.file_path, encoding=self.encoding)
        
        documents = []
        
        for idx, row in df.iterrows():
            # Build content from specified columns or all columns
            if self.content_columns:
                content_parts = [
                    f"{col}: {row[col]}" 
                    for col in self.content_columns 
                    if col in df.columns
                ]
            else:
                content_parts = [
                    f"{col}: {row[col]}" 
                    for col in df.columns
                ]
            
            content = "\n".join(content_parts)
            
            # Build metadata
            metadata = {
                "source": self.file_path,
                "source_type": "csv",
                "row_index": idx
            }
            
            if self.metadata_columns:
                for col in self.metadata_columns:
                    if col in df.columns:
                        metadata[col] = row[col]
            
            documents.append(Document(page_content=content, metadata=metadata))
        
        return documents


class BigQueryLoader:
    """
    Load data from BigQuery tables.
    
    Executes SQL queries and converts results to documents.
    """
    
    def __init__(
        self,
        project_id: str,
        dataset_id: Optional[str] = None,
        table_id: Optional[str] = None,
        query: Optional[str] = None,
        content_columns: List[str] = None,
        metadata_columns: List[str] = None
    ):
        """
        Initialize BigQuery loader.
        
        Args:
            project_id: GCP project ID
            dataset_id: BigQuery dataset ID
            table_id: BigQuery table ID
            query: Custom SQL query (alternative to dataset_id/table_id)
            content_columns: Columns to use as document content
            metadata_columns: Columns to include as metadata
        """
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.table_id = table_id
        self.query = query
        self.content_columns = content_columns
        self.metadata_columns = metadata_columns
        
        # Initialize BigQuery client
        self.client = bigquery.Client(project=project_id)
    
    def load(self) -> List[Document]:
        """
        Load data from BigQuery and convert to documents.
        
        Returns:
            List of Document objects
        """
        # Build query if not provided
        if self.query:
            query = self.query
        elif self.dataset_id and self.table_id:
            query = f"""
            SELECT * 
            FROM `{self.project_id}.{self.dataset_id}.{self.table_id}`
            """
        else:
            raise ValueError("Must provide either query or dataset_id/table_id")
        
        # Execute query
        query_job = self.client.query(query)
        df = query_job.to_dataframe()
        
        documents = []
        
        for idx, row in df.iterrows():
            # Build content
            if self.content_columns:
                content_parts = [
                    f"{col}: {row[col]}" 
                    for col in self.content_columns 
                    if col in df.columns
                ]
            else:
                content_parts = [
                    f"{col}: {row[col]}" 
                    for col in df.columns
                ]
            
            content = "\n".join(content_parts)
            
            # Build metadata
            metadata = {
                "source": f"{self.dataset_id}.{self.table_id}" if self.dataset_id else "bigquery_query",
                "source_type": "bigquery",
                "row_index": idx
            }
            
            if self.metadata_columns:
                for col in self.metadata_columns:
                    if col in df.columns:
                        metadata[col] = row[col]
            
            documents.append(Document(page_content=content, metadata=metadata))
        
        return documents
    
    def load_to_csv(self, output_path: str) -> str:
        """
        Export BigQuery results to CSV file.
        
        Args:
            output_path: Path to save CSV file
            
        Returns:
            Path to saved CSV file
        """
        documents = self.load()
        
        # Convert documents back to DataFrame
        data = []
        for doc in documents:
            row_data = {"content": doc.page_content}
            row_data.update(doc.metadata)
            data.append(row_data)
        
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)
        
        return output_path
