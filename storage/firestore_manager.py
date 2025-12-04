"""Firestore document storage and management."""

from typing import List, Dict, Any, Optional
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter
from config.settings import settings
import json
from datetime import datetime


class FirestoreManager:
    """Manage document storage in Firestore."""
    
    def __init__(self):
        """Initialize Firestore client."""
        self.db = firestore.Client(
            project=settings.gcp_project_id,
            database=settings.firestore_database
        )
        
        # Collection names
        self.documents_collection = "documents"
        self.chunks_collection = "chunks"
        self.embeddings_collection = "embeddings"
        self.metadata_collection = "metadata"
    
    def store_document(self, doc_id: str, document: Dict[str, Any]) -> str:
        """
        Store a document in Firestore.
        
        Args:
            doc_id: Unique document identifier
            document: Document data with 'content' and 'metadata'
            
        Returns:
            Document ID
        """
        try:
            doc_ref = self.db.collection(self.documents_collection).document(doc_id)
            
            doc_data = {
                "content": document.get("content", ""),
                "metadata": document.get("metadata", {}),
                "created_at": firestore.SERVER_TIMESTAMP,
                "updated_at": firestore.SERVER_TIMESTAMP,
            }
            
            doc_ref.set(doc_data)
            return doc_id
            
        except Exception as e:
            raise Exception(f"Error storing document in Firestore: {str(e)}")
    
    def store_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Store multiple documents in Firestore (batch operation).
        
        Args:
            documents: List of documents, each with 'doc_id', 'content', 'metadata'
            
        Returns:
            List of document IDs
        """
        doc_ids = []
        batch = self.db.batch()
        batch_count = 0
        
        try:
            for doc in documents:
                doc_id = doc.get("doc_id") or self._generate_doc_id()
                doc_ref = self.db.collection(self.documents_collection).document(doc_id)
                
                doc_data = {
                    "content": doc.get("content", ""),
                    "metadata": doc.get("metadata", {}),
                    "created_at": firestore.SERVER_TIMESTAMP,
                    "updated_at": firestore.SERVER_TIMESTAMP,
                }
                
                batch.set(doc_ref, doc_data)
                doc_ids.append(doc_id)
                batch_count += 1
                
                # Firestore batch limit is 500 operations
                if batch_count >= 500:
                    batch.commit()
                    batch = self.db.batch()
                    batch_count = 0
            
            # Commit remaining documents
            if batch_count > 0:
                batch.commit()
            
            return doc_ids
            
        except Exception as e:
            raise Exception(f"Error batch storing documents: {str(e)}")
    
    def store_chunk(self, chunk_id: str, chunk_data: Dict[str, Any]) -> str:
        """
        Store a document chunk in Firestore.
        
        Args:
            chunk_id: Unique chunk identifier
            chunk_data: Chunk data with content, metadata, embedding_id
            
        Returns:
            Chunk ID
        """
        try:
            chunk_ref = self.db.collection(self.chunks_collection).document(chunk_id)
            
            data = {
                "content": chunk_data.get("content", ""),
                "metadata": chunk_data.get("metadata", {}),
                "parent_doc_id": chunk_data.get("parent_doc_id"),
                "embedding_id": chunk_data.get("embedding_id"),
                "created_at": firestore.SERVER_TIMESTAMP,
            }
            
            chunk_ref.set(data)
            return chunk_id
            
        except Exception as e:
            raise Exception(f"Error storing chunk: {str(e)}")
    
    def store_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """
        Store multiple chunks in Firestore (batch operation).
        
        Args:
            chunks: List of chunks with chunk_id, content, metadata
            
        Returns:
            List of chunk IDs
        """
        chunk_ids = []
        batch = self.db.batch()
        batch_count = 0
        
        try:
            for chunk in chunks:
                chunk_id = chunk.get("chunk_id") or self._generate_doc_id()
                chunk_ref = self.db.collection(self.chunks_collection).document(chunk_id)
                
                data = {
                    "content": chunk.get("content", ""),
                    "metadata": chunk.get("metadata", {}),
                    "parent_doc_id": chunk.get("parent_doc_id"),
                    "embedding_id": chunk.get("embedding_id"),
                    "created_at": firestore.SERVER_TIMESTAMP,
                }
                
                batch.set(chunk_ref, data)
                chunk_ids.append(chunk_id)
                batch_count += 1
                
                if batch_count >= 500:
                    batch.commit()
                    batch = self.db.batch()
                    batch_count = 0
            
            if batch_count > 0:
                batch.commit()
            
            return chunk_ids
            
        except Exception as e:
            raise Exception(f"Error batch storing chunks: {str(e)}")
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a document from Firestore.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document data or None if not found
        """
        try:
            doc_ref = self.db.collection(self.documents_collection).document(doc_id)
            doc = doc_ref.get()
            
            if doc.exists:
                return doc.to_dict()
            return None
            
        except Exception as e:
            raise Exception(f"Error retrieving document: {str(e)}")
    
    def get_chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a chunk from Firestore.
        
        Args:
            chunk_id: Chunk ID
            
        Returns:
            Chunk data or None if not found
        """
        try:
            chunk_ref = self.db.collection(self.chunks_collection).document(chunk_id)
            chunk = chunk_ref.get()
            
            if chunk.exists:
                data = chunk.to_dict()
                data["chunk_id"] = chunk_id
                return data
            return None
            
        except Exception as e:
            raise Exception(f"Error retrieving chunk: {str(e)}")
    
    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieve multiple chunks by their IDs.
        
        Args:
            chunk_ids: List of chunk IDs
            
        Returns:
            List of chunk data
        """
        chunks = []
        
        for chunk_id in chunk_ids:
            chunk = self.get_chunk(chunk_id)
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def query_documents(
        self, 
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Query documents with filters.
        
        Args:
            filters: Dictionary of field filters (e.g., {"source_type": "pdf"})
            limit: Maximum number of results
            
        Returns:
            List of matching documents
        """
        try:
            query = self.db.collection(self.documents_collection)
            
            if filters:
                for field, value in filters.items():
                    query = query.where(filter=FieldFilter(f"metadata.{field}", "==", value))
            
            query = query.limit(limit)
            docs = query.stream()
            
            results = []
            for doc in docs:
                data = doc.to_dict()
                data["doc_id"] = doc.id
                results.append(data)
            
            return results
            
        except Exception as e:
            raise Exception(f"Error querying documents: {str(e)}")
    
    def delete_document(self, doc_id: str) -> bool:
        """
        Delete a document from Firestore.
        
        Args:
            doc_id: Document ID
            
        Returns:
            True if successful
        """
        try:
            self.db.collection(self.documents_collection).document(doc_id).delete()
            return True
        except Exception as e:
            raise Exception(f"Error deleting document: {str(e)}")
    
    def delete_chunks_by_parent(self, parent_doc_id: str) -> int:
        """
        Delete all chunks belonging to a parent document.
        
        Args:
            parent_doc_id: Parent document ID
            
        Returns:
            Number of chunks deleted
        """
        try:
            chunks_query = self.db.collection(self.chunks_collection).where(
                filter=FieldFilter("parent_doc_id", "==", parent_doc_id)
            )
            
            chunks = chunks_query.stream()
            count = 0
            
            batch = self.db.batch()
            for chunk in chunks:
                batch.delete(chunk.reference)
                count += 1
                
                if count % 500 == 0:
                    batch.commit()
                    batch = self.db.batch()
            
            if count % 500 != 0:
                batch.commit()
            
            return count
            
        except Exception as e:
            raise Exception(f"Error deleting chunks: {str(e)}")
    
    def _generate_doc_id(self) -> str:
        """Generate a unique document ID."""
        import uuid
        return str(uuid.uuid4())
    
    def initialize_collections(self):
        """Initialize Firestore collections with indexes."""
        try:
            # Create sample documents to initialize collections
            collections = [
                self.documents_collection,
                self.chunks_collection,
                self.embeddings_collection,
                self.metadata_collection
            ]
            
            for collection in collections:
                # Check if collection exists by trying to get a document
                ref = self.db.collection(collection).document("_init")
                ref.set({"initialized": True, "timestamp": firestore.SERVER_TIMESTAMP})
                # Delete the init document
                ref.delete()
            
            print("Firestore collections initialized successfully")
            
        except Exception as e:
            print(f"Error initializing collections: {str(e)}")
