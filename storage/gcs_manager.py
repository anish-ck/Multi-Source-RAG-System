"""Google Cloud Storage management for file uploads."""

from typing import Optional, List
from google.cloud import storage
from config.settings import settings
import mimetypes
import os


class GCSManager:
    """Manage file uploads and downloads with Google Cloud Storage."""
    
    def __init__(self):
        """Initialize GCS client."""
        self.client = storage.Client(project=settings.gcp_project_id)
        self.bucket_name = settings.gcs_bucket
        self.bucket = self.client.bucket(self.bucket_name)
    
    def upload_file(
        self, 
        source_file_path: str, 
        destination_blob_name: Optional[str] = None,
        make_public: bool = False
    ) -> str:
        """
        Upload a file to GCS.
        
        Args:
            source_file_path: Local file path
            destination_blob_name: Optional custom blob name
            make_public: Whether to make the file publicly accessible
            
        Returns:
            GCS URI (gs://bucket/blob)
        """
        try:
            if destination_blob_name is None:
                destination_blob_name = os.path.basename(source_file_path)
            
            blob = self.bucket.blob(destination_blob_name)
            
            # Detect content type
            content_type, _ = mimetypes.guess_type(source_file_path)
            if content_type:
                blob.content_type = content_type
            
            blob.upload_from_filename(source_file_path)
            
            if make_public:
                blob.make_public()
            
            return f"gs://{self.bucket_name}/{destination_blob_name}"
            
        except Exception as e:
            raise Exception(f"Error uploading file to GCS: {str(e)}")
    
    def upload_from_bytes(
        self,
        file_bytes: bytes,
        destination_blob_name: str,
        content_type: Optional[str] = None,
        make_public: bool = False
    ) -> str:
        """
        Upload file from bytes to GCS.
        
        Args:
            file_bytes: File content as bytes
            destination_blob_name: Blob name in bucket
            content_type: MIME type of the file
            make_public: Whether to make the file publicly accessible
            
        Returns:
            GCS URI
        """
        try:
            blob = self.bucket.blob(destination_blob_name)
            
            if content_type:
                blob.content_type = content_type
            
            blob.upload_from_string(file_bytes)
            
            if make_public:
                blob.make_public()
            
            return f"gs://{self.bucket_name}/{destination_blob_name}"
            
        except Exception as e:
            raise Exception(f"Error uploading bytes to GCS: {str(e)}")
    
    def download_file(
        self, 
        blob_name: str, 
        destination_file_path: str
    ) -> str:
        """
        Download a file from GCS.
        
        Args:
            blob_name: Name of blob in bucket
            destination_file_path: Local path to save file
            
        Returns:
            Local file path
        """
        try:
            blob = self.bucket.blob(blob_name)
            blob.download_to_filename(destination_file_path)
            
            return destination_file_path
            
        except Exception as e:
            raise Exception(f"Error downloading file from GCS: {str(e)}")
    
    def download_as_bytes(self, blob_name: str) -> bytes:
        """
        Download file as bytes from GCS.
        
        Args:
            blob_name: Name of blob in bucket
            
        Returns:
            File content as bytes
        """
        try:
            blob = self.bucket.blob(blob_name)
            return blob.download_as_bytes()
            
        except Exception as e:
            raise Exception(f"Error downloading bytes from GCS: {str(e)}")
    
    def list_blobs(self, prefix: Optional[str] = None) -> List[str]:
        """
        List all blobs in the bucket.
        
        Args:
            prefix: Optional prefix to filter blobs
            
        Returns:
            List of blob names
        """
        try:
            blobs = self.client.list_blobs(self.bucket_name, prefix=prefix)
            return [blob.name for blob in blobs]
            
        except Exception as e:
            raise Exception(f"Error listing blobs: {str(e)}")
    
    def delete_blob(self, blob_name: str) -> bool:
        """
        Delete a blob from GCS.
        
        Args:
            blob_name: Name of blob to delete
            
        Returns:
            True if successful
        """
        try:
            blob = self.bucket.blob(blob_name)
            blob.delete()
            return True
            
        except Exception as e:
            raise Exception(f"Error deleting blob: {str(e)}")
    
    def blob_exists(self, blob_name: str) -> bool:
        """
        Check if a blob exists in the bucket.
        
        Args:
            blob_name: Name of blob to check
            
        Returns:
            True if blob exists
        """
        try:
            blob = self.bucket.blob(blob_name)
            return blob.exists()
            
        except Exception as e:
            raise Exception(f"Error checking blob existence: {str(e)}")
    
    def get_public_url(self, blob_name: str) -> str:
        """
        Get public URL for a blob.
        
        Args:
            blob_name: Name of blob
            
        Returns:
            Public URL
        """
        blob = self.bucket.blob(blob_name)
        return blob.public_url
    
    def generate_signed_url(
        self, 
        blob_name: str, 
        expiration_minutes: int = 60
    ) -> str:
        """
        Generate a signed URL for temporary access.
        
        Args:
            blob_name: Name of blob
            expiration_minutes: URL expiration time in minutes
            
        Returns:
            Signed URL
        """
        try:
            from datetime import timedelta
            
            blob = self.bucket.blob(blob_name)
            
            url = blob.generate_signed_url(
                expiration=timedelta(minutes=expiration_minutes),
                method='GET'
            )
            
            return url
            
        except Exception as e:
            raise Exception(f"Error generating signed URL: {str(e)}")
