"""Local FAISS-based vector retriever as fallback for Vertex AI Vector Search."""

from typing import List, Dict, Any
import numpy as np
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from indexing.vertex_ai_index import VertexAIVectorIndex
from storage.firestore_manager import FirestoreManager


class LocalVectorRetriever:
    """Retrieve documents using local FAISS index (fallback for Vertex AI)."""
    
    def __init__(self):
        """Initialize local vector retriever."""
        self.vector_index = VertexAIVectorIndex()
        self.firestore = FirestoreManager()
        
        # Local FAISS index
        self.faiss_index = None
        self.chunk_ids = []
        self.dimension = 768  # text-embedding-005 dimension
        
        if FAISS_AVAILABLE:
            # Initialize FAISS index
            self.faiss_index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine with normalized vectors)
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        Add documents to local FAISS index.
        
        Args:
            documents: List of documents with embeddings
        """
        if not FAISS_AVAILABLE or not documents:
            return
        
        embeddings = []
        for doc in documents:
            if "embedding" in doc:
                embedding = np.array(doc["embedding"], dtype=np.float32)
                # Normalize for cosine similarity
                embedding = embedding / np.linalg.norm(embedding)
                embeddings.append(embedding)
                self.chunk_ids.append(doc.get("chunk_id", ""))
        
        if embeddings:
            embeddings_array = np.array(embeddings)
            self.faiss_index.add(embeddings_array)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        min_similarity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents using local FAISS search.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of retrieved documents with scores
        """
        if not FAISS_AVAILABLE:
            print("⚠️  FAISS not available. Install with: pip install faiss-cpu")
            return []
        
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            print("⚠️  No documents indexed in local FAISS. Upload documents first.")
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.vector_index.generate_query_embedding(query)
            query_vector = np.array([query_embedding], dtype=np.float32)
            
            # Normalize for cosine similarity
            query_vector = query_vector / np.linalg.norm(query_vector)
            
            # Search FAISS index
            k = min(top_k, self.faiss_index.ntotal)
            distances, indices = self.faiss_index.search(query_vector, k)
            
            # Retrieve full documents from Firestore
            documents = []
            for i, (idx, distance) in enumerate(zip(indices[0], distances[0])):
                if distance >= min_similarity and idx < len(self.chunk_ids):
                    chunk_id = self.chunk_ids[idx]
                    
                    # Get chunk from Firestore
                    chunk = self.firestore.get_chunk(chunk_id)
                    
                    if chunk:
                        chunk["retrieval_score"] = float(distance)
                        chunk["retrieval_method"] = "local_faiss"
                        chunk["rank"] = i + 1
                        documents.append(chunk)
            
            return documents
            
        except Exception as e:
            print(f"Error in local FAISS retrieval: {str(e)}")
            return []
    
    def clear_index(self):
        """Clear the local FAISS index."""
        if FAISS_AVAILABLE:
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            self.chunk_ids = []
