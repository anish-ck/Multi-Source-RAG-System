"""Firestore-backed document store for persistent storage."""

from typing import List, Dict, Any, Optional, Sequence, Tuple
from google.cloud import firestore
from langchain_core.stores import BaseStore


class FirestoreDocumentStore(BaseStore[str, str]):
    """
    Persistent document store using Google Cloud Firestore.
    
    Replaces LangChain's InMemoryStore with cloud-native persistence.
    Stores raw document content indexed by unique IDs.
    """
    
    def __init__(
        self,
        project_id: str,
        collection_name: str = "rag_documents",
        database_name: str = "(default)"
    ):
        """
        Initialize Firestore document store.
        
        Args:
            project_id: GCP project ID
            collection_name: Firestore collection name
            database_name: Firestore database name
        """
        self.project_id = project_id
        self.collection_name = collection_name
        self.database_name = database_name
        
        # Initialize Firestore client
        self.db = firestore.Client(
            project=project_id,
            database=database_name
        )
        self.collection = self.db.collection(collection_name)
    
    def mget(self, keys: Sequence[str]) -> List[Optional[str]]:
        """
        Get multiple documents by keys.
        
        Args:
            keys: List of document IDs
            
        Returns:
            List of document contents (None if not found)
        """
        results = []
        
        for key in keys:
            doc_ref = self.collection.document(key)
            doc = doc_ref.get()
            
            if doc.exists:
                data = doc.to_dict()
                results.append(data.get("content"))
            else:
                results.append(None)
        
        return results
    
    def mset(self, key_value_pairs: Sequence[Tuple[str, str]]) -> None:
        """
        Set multiple documents.
        
        Args:
            key_value_pairs: List of (doc_id, content) tuples
        """
        batch = self.db.batch()
        
        for key, value in key_value_pairs:
            doc_ref = self.collection.document(key)
            batch.set(doc_ref, {
                "content": value,
                "doc_id": key
            })
        
        batch.commit()
    
    def mdelete(self, keys: Sequence[str]) -> None:
        """
        Delete multiple documents.
        
        Args:
            keys: List of document IDs to delete
        """
        batch = self.db.batch()
        
        for key in keys:
            doc_ref = self.collection.document(key)
            batch.delete(doc_ref)
        
        batch.commit()
    
    def yield_keys(self, prefix: Optional[str] = None) -> List[str]:
        """
        Get all document keys, optionally filtered by prefix.
        
        Args:
            prefix: Optional prefix to filter keys
            
        Returns:
            List of document IDs
        """
        if prefix:
            # Query documents with prefix
            query = self.collection.where("doc_id", ">=", prefix).where(
                "doc_id", "<", prefix + "\uf8ff"
            )
            docs = query.stream()
        else:
            # Get all documents
            docs = self.collection.stream()
        
        return [doc.id for doc in docs]
    
    def get(self, key: str) -> Optional[str]:
        """
        Get single document by key.
        
        Args:
            key: Document ID
            
        Returns:
            Document content or None
        """
        results = self.mget([key])
        return results[0] if results else None
    
    def set(self, key: str, value: str) -> None:
        """
        Set single document.
        
        Args:
            key: Document ID
            value: Document content
        """
        self.mset([(key, value)])
    
    def delete(self, key: str) -> None:
        """
        Delete single document.
        
        Args:
            key: Document ID
        """
        self.mdelete([key])
    
    def get_with_metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Get document with full metadata.
        
        Args:
            key: Document ID
            
        Returns:
            Document dict with content and metadata
        """
        doc_ref = self.collection.document(key)
        doc = doc_ref.get()
        
        if doc.exists:
            return doc.to_dict()
        return None
    
    def set_with_metadata(
        self, 
        key: str, 
        value: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Set document with additional metadata.
        
        Args:
            key: Document ID
            value: Document content
            metadata: Additional metadata fields
        """
        doc_ref = self.collection.document(key)
        data = {
            "content": value,
            "doc_id": key
        }
        
        if metadata:
            data.update(metadata)
        
        doc_ref.set(data)
    
    def count(self) -> int:
        """
        Count total documents in store.
        
        Returns:
            Number of documents
        """
        docs = self.collection.stream()
        return sum(1 for _ in docs)
    
    def clear(self) -> None:
        """
        Delete all documents in collection.
        
        Warning: This deletes all data!
        """
        # Firestore requires batch deletion
        docs = self.collection.limit(500).stream()
        deleted = 0
        
        while True:
            batch = self.db.batch()
            docs_batch = list(docs)
            
            if not docs_batch:
                break
            
            for doc in docs_batch:
                batch.delete(doc.reference)
                deleted += 1
            
            batch.commit()
            
            # Get next batch
            docs = self.collection.limit(500).stream()
        
        print(f"Deleted {deleted} documents from {self.collection_name}")
