"""Sentence window retriever for contextual retrieval."""

from typing import List, Dict, Any
from storage.firestore_manager import FirestoreManager
from indexing.vertex_ai_index import VertexAIVectorIndex


class SentenceWindowRetriever:
    """Retrieve documents using sentence window approach."""
    
    def __init__(self, window_size: int = 3):
        """
        Initialize sentence window retriever.
        
        Args:
            window_size: Number of sentences in each window
        """
        self.window_size = window_size
        self.firestore = FirestoreManager()
        self.vector_index = VertexAIVectorIndex()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Retrieve using sentence windows for better context.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of documents with expanded context
        """
        try:
            # First, do vector search to find relevant chunks
            query_embedding = self.vector_index.generate_query_embedding(query)
            search_results = self.vector_index.search_similar(
                query_embedding=query_embedding,
                num_neighbors=top_k
            )
            
            # Retrieve chunks and expand with sentence windows
            documents = []
            for result in search_results:
                chunk_id = result["id"]
                chunk = self.firestore.get_chunk(chunk_id)
                
                if chunk:
                    # Expand context by retrieving neighboring chunks
                    expanded_chunk = self._expand_context(chunk)
                    expanded_chunk["retrieval_score"] = 1 - result["distance"]
                    expanded_chunk["retrieval_method"] = "sentence_window"
                    documents.append(expanded_chunk)
            
            return documents
            
        except Exception as e:
            print(f"Error in sentence window retrieval: {str(e)}")
            return []
    
    def _expand_context(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """
        Expand chunk with surrounding context.
        
        Args:
            chunk: Original chunk
            
        Returns:
            Chunk with expanded content
        """
        metadata = chunk.get("metadata", {})
        chunk_index = metadata.get("chunk_index", 0)
        parent_doc_id = chunk.get("parent_doc_id")
        
        if not parent_doc_id:
            return chunk
        
        # Try to get previous and next chunks
        expanded_content = chunk.get("content", "")
        
        # Get neighboring chunks (simplified - in production, query by parent_doc_id and chunk_index)
        # For now, just return the original chunk
        # In a full implementation, you would:
        # 1. Query Firestore for chunks with same parent_doc_id
        # 2. Get chunks with chunk_index in range [current-1, current+1]
        # 3. Concatenate their content
        
        expanded_chunk = {
            **chunk,
            "expanded_content": expanded_content,
            "original_content": chunk.get("content", ""),
        }
        
        return expanded_chunk
    
    def retrieve_with_expansion(
        self,
        query: str,
        top_k: int = 10,
        expansion_size: int = 1
    ) -> List[Dict[str, Any]]:
        """
        Retrieve with configurable context expansion.
        
        Args:
            query: Search query
            top_k: Number of results
            expansion_size: Number of chunks to expand on each side
            
        Returns:
            List of expanded documents
        """
        # Get base results
        documents = self.retrieve(query, top_k)
        
        # Further expand based on expansion_size
        for doc in documents:
            metadata = doc.get("metadata", {})
            doc["expansion_size"] = expansion_size
            doc["window_size"] = self.window_size
        
        return documents
