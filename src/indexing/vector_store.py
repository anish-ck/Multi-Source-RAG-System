"""Vertex AI Vector Search integration for document embeddings."""

from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_google_vertexai import (
    VectorSearchVectorStore,
    VertexAIEmbeddings
)


class VertexAIVectorStore:
    """
    Wrapper for Vertex AI Vector Search with LangChain integration.
    
    Uses existing Vertex AI Matching Engine index and endpoint
    for production-ready vector similarity search.
    """
    
    def __init__(
        self,
        project_id: str,
        region: str,
        gcs_bucket_name: str,
        index_id: str,
        endpoint_id: str,
        embedding_model_name: str = "text-embedding-005",
        stream_update: bool = True
    ):
        """
        Initialize Vertex AI Vector Store.
        
        Args:
            project_id: GCP project ID
            region: GCP region (e.g., 'us-central1')
            gcs_bucket_name: Cloud Storage bucket for staging
            index_id: Vertex AI Vector Search index ID (numeric)
            endpoint_id: Vertex AI Vector Search endpoint ID (numeric)
            embedding_model_name: Vertex AI embedding model
            stream_update: Enable streaming updates to index
        """
        self.project_id = project_id
        self.region = region
        self.gcs_bucket_name = gcs_bucket_name
        self.index_id = index_id
        self.endpoint_id = endpoint_id
        self.embedding_model_name = embedding_model_name
        self.stream_update = stream_update
        
        # Initialize embeddings
        self.embeddings = VertexAIEmbeddings(model_name=embedding_model_name)
        
        # Initialize vector store
        self.vectorstore = VectorSearchVectorStore.from_components(
            project_id=project_id,
            region=region,
            gcs_bucket_name=gcs_bucket_name,
            index_id=index_id,
            endpoint_id=endpoint_id,
            embedding=self.embeddings,
            stream_update=stream_update
        )
    
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to vector store.
        
        Args:
            documents: List of LangChain Document objects
            batch_size: Number of documents to process at once
            
        Returns:
            List of document IDs
        """
        # Add documents in batches
        all_ids = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            ids = self.vectorstore.add_documents(batch)
            all_ids.extend(ids)
            
            print(f"Added batch {i//batch_size + 1}: {len(batch)} documents")
        
        return all_ids
    
    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 100
    ) -> List[str]:
        """
        Add texts with metadata to vector store.
        
        Args:
            texts: List of text strings
            metadatas: List of metadata dicts (one per text)
            batch_size: Number of texts to process at once
            
        Returns:
            List of document IDs
        """
        all_ids = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size] if metadatas else None
            
            ids = self.vectorstore.add_texts(
                texts=batch_texts,
                metadatas=batch_metadatas
            )
            all_ids.extend(ids)
            
            print(f"Added batch {i//batch_size + 1}: {len(batch_texts)} texts")
        
        return all_ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            k: Number of results to return
            filter: Metadata filter (optional)
            
        Returns:
            List of similar Document objects
        """
        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter
        )
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """
        Search for similar documents with similarity scores.
        
        Args:
            query: Query text
            k: Number of results to return
            filter: Metadata filter (optional)
            
        Returns:
            List of (Document, score) tuples
        """
        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
    
    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search using Maximum Marginal Relevance for diversity.
        
        Args:
            query: Query text
            k: Number of results to return
            fetch_k: Number of candidates to fetch
            lambda_mult: Diversity parameter (0=max diversity, 1=min diversity)
            filter: Metadata filter (optional)
            
        Returns:
            List of diverse Document objects
        """
        return self.vectorstore.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter
        )
    
    def as_retriever(self, **kwargs):
        """
        Convert to LangChain retriever interface.
        
        Args:
            **kwargs: Arguments for retriever configuration
            
        Returns:
            LangChain retriever object
        """
        return self.vectorstore.as_retriever(**kwargs)
    
    @property
    def get_vectorstore(self):
        """Get underlying LangChain vector store."""
        return self.vectorstore
