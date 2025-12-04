"""Configuration management for the RAG application."""

import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Settings(BaseModel):
    """Application settings loaded from environment variables."""
    
    # Google Cloud Configuration
    gcp_project_id: str = Field(default_factory=lambda: os.getenv("GCP_PROJECT_ID", "cognel"))
    gcp_region: str = Field(default_factory=lambda: os.getenv("GCP_REGION", "us-central1"))
    gcs_bucket: str = Field(default_factory=lambda: os.getenv("GCS_BUCKET", "cognel-rag-bucket"))
    
    # Vertex AI Vector Search
    index_id: str = Field(default_factory=lambda: os.getenv("INDEX_ID", "7047370355765149696"))
    endpoint_id: str = Field(default_factory=lambda: os.getenv("ENDPOINT_ID", "4440956051889586176"))
    
    # Firestore
    firestore_database: str = Field(default_factory=lambda: os.getenv("FIRESTORE_DATABASE", "multisource-rag"))
    
    # Models
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-005"))
    generation_model: str = Field(default_factory=lambda: os.getenv("GENERATION_MODEL", "gemini-2.0-flash"))
    
    # Service Account
    google_application_credentials: Optional[str] = Field(
        default_factory=lambda: os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    )
    
    # Processing Configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_retrievals: int = 10
    top_k_rerank: int = 5
    
    # Vector Search Configuration
    embedding_dimension: int = 768  # text-embedding-005 dimension
    num_neighbors: int = 10
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
