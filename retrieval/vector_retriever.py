"""Vector similarity-based retriever."""

from typing import List, Dict, Any
from indexing.vertex_ai_index import VertexAIVectorIndex
from storage.firestore_manager import FirestoreManager


class VectorRetriever:
    """Retrieve documents using vector similarity search."""
    
    def __init__(self):
        """Initialize vector retriever."""
        self.vector_index = VertexAIVectorIndex()
        self.firestore = FirestoreManager()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents using vector search.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of retrieved documents with scores
        """
        try:
            # Generate query embedding
            query_embedding = self.vector_index.generate_query_embedding(query)
            
            # Search similar vectors
            search_results = self.vector_index.search_similar(
                query_embedding=query_embedding,
                num_neighbors=top_k
            )
            
            # Retrieve full documents from Firestore
            documents = []
            for result in search_results:
                chunk_id = result["id"]
                similarity = 1 - result["distance"]  # Convert distance to similarity
                
                if similarity >= min_similarity:
                    # Get chunk from Firestore
                    chunk = self.firestore.get_chunk(chunk_id)
                    
                    if chunk:
                        chunk["retrieval_score"] = similarity
                        chunk["retrieval_method"] = "vector_search"
                        documents.append(chunk)
            
            return documents
            
        except Exception as e:
            print(f"Error in vector retrieval: {str(e)}")
            return []
    
    def retrieve_with_filter(
        self,
        query: str,
        filters: Dict[str, Any],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents with metadata filters.
        
        Args:
            query: Search query
            filters: Metadata filters
            top_k: Number of results
            
        Returns:
            Filtered and retrieved documents
        """
        # Get initial results
        documents = self.retrieve(query, top_k=top_k * 2)  # Get more to account for filtering
        
        # Apply filters
        filtered_docs = []
        for doc in documents:
            metadata = doc.get("metadata", {})
            
            # Check if document matches all filters
            matches = all(
                metadata.get(key) == value
                for key, value in filters.items()
            )
            
            if matches:
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
        
        return filtered_docs
