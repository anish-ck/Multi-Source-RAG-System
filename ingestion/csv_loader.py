"""CSV and database loader for structured data."""

import pandas as pd
from typing import List, Dict, Any, Optional
from google.cloud import storage
import io


class CSVLoader:
    """Load and process CSV files and database exports."""
    
    def __init__(self):
        """Initialize CSV loader."""
        self.gcs_client = None
    
    def load_from_file(self, file_path: str, **kwargs) -> List[Dict[str, Any]]:
        """
        Load data from local CSV file.
        
        Args:
            file_path: Path to CSV file
            **kwargs: Additional arguments for pandas.read_csv
            
        Returns:
            List of document chunks with metadata
        """
        try:
            df = pd.read_csv(file_path, **kwargs)
            return self._dataframe_to_documents(df, source=file_path)
        except Exception as e:
            raise Exception(f"Error loading CSV from {file_path}: {str(e)}")
    
    def load_from_bytes(self, csv_bytes: bytes, filename: str, **kwargs) -> List[Dict[str, Any]]:
        """
        Load data from CSV bytes (e.g., uploaded file).
        
        Args:
            csv_bytes: CSV file content as bytes
            filename: Original filename for metadata
            **kwargs: Additional arguments for pandas.read_csv
            
        Returns:
            List of document chunks with metadata
        """
        try:
            csv_stream = io.BytesIO(csv_bytes)
            df = pd.read_csv(csv_stream, **kwargs)
            return self._dataframe_to_documents(df, source=filename)
        except Exception as e:
            raise Exception(f"Error loading CSV from bytes: {str(e)}")
    
    def load_from_gcs(self, bucket_name: str, blob_name: str, **kwargs) -> List[Dict[str, Any]]:
        """
        Load CSV from Google Cloud Storage.
        
        Args:
            bucket_name: GCS bucket name
            blob_name: Blob name in bucket
            **kwargs: Additional arguments for pandas.read_csv
            
        Returns:
            List of document chunks with metadata
        """
        try:
            if not self.gcs_client:
                self.gcs_client = storage.Client()
            
            bucket = self.gcs_client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            csv_bytes = blob.download_as_bytes()
            
            csv_stream = io.BytesIO(csv_bytes)
            df = pd.read_csv(csv_stream, **kwargs)
            
            return self._dataframe_to_documents(
                df, 
                source=f"gs://{bucket_name}/{blob_name}"
            )
        except Exception as e:
            raise Exception(f"Error loading CSV from GCS: {str(e)}")
    
    def load_from_dataframe(self, df: pd.DataFrame, source: str = "dataframe") -> List[Dict[str, Any]]:
        """
        Convert pandas DataFrame to documents.
        
        Args:
            df: Pandas DataFrame
            source: Source identifier for metadata
            
        Returns:
            List of document chunks with metadata
        """
        return self._dataframe_to_documents(df, source=source)
    
    def _dataframe_to_documents(self, df: pd.DataFrame, source: str) -> List[Dict[str, Any]]:
        """
        Convert DataFrame rows to document format.
        
        Args:
            df: Pandas DataFrame
            source: Source identifier
            
        Returns:
            List of documents with metadata
        """
        documents = []
        
        # Get column names
        columns = df.columns.tolist()
        
        # Identify potential text columns (non-numeric)
        text_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        for idx, row in df.iterrows():
            # Create text representation of the row
            content_parts = []
            
            for col in columns:
                value = row[col]
                if pd.notna(value):  # Skip NaN values
                    content_parts.append(f"{col}: {value}")
            
            content = "\n".join(content_parts)
            
            # Extract metadata
            metadata = {
                "source": source,
                "source_type": "csv",
                "row_index": int(idx),
                "columns": columns,
            }
            
            # Add first few columns as separate metadata fields
            for col in columns[:5]:  # Limit to first 5 columns
                value = row[col]
                if pd.notna(value):
                    # Convert to appropriate type for JSON serialization
                    if isinstance(value, (int, float, bool, str)):
                        metadata[f"field_{col}"] = value
            
            document = {
                "content": content,
                "metadata": metadata
            }
            
            documents.append(document)
        
        return documents
    
    def load_excel(self, file_path: str, sheet_name: Optional[str] = None, **kwargs) -> List[Dict[str, Any]]:
        """
        Load data from Excel file.
        
        Args:
            file_path: Path to Excel file
            sheet_name: Specific sheet to load (None for first sheet)
            **kwargs: Additional arguments for pandas.read_excel
            
        Returns:
            List of document chunks with metadata
        """
        try:
            if sheet_name:
                df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
            else:
                df = pd.read_excel(file_path, **kwargs)
            
            return self._dataframe_to_documents(df, source=file_path)
        except Exception as e:
            raise Exception(f"Error loading Excel from {file_path}: {str(e)}")
    
    def aggregate_data(
        self, 
        df: pd.DataFrame, 
        group_by: List[str], 
        agg_column: str,
        agg_func: str = 'sum'
    ) -> List[Dict[str, Any]]:
        """
        Aggregate data before converting to documents.
        
        Args:
            df: Pandas DataFrame
            group_by: Columns to group by
            agg_column: Column to aggregate
            agg_func: Aggregation function ('sum', 'mean', 'count', etc.)
            
        Returns:
            List of aggregated documents
        """
        try:
            agg_df = df.groupby(group_by)[agg_column].agg(agg_func).reset_index()
            return self._dataframe_to_documents(
                agg_df, 
                source=f"aggregated_data_{agg_func}"
            )
        except Exception as e:
            raise Exception(f"Error aggregating data: {str(e)}")
