"""Vertex AI Vector Search integration for embedding and retrieval."""

from typing import List, Dict, Any, Optional
from google.cloud import aiplatform
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
import numpy as np
from config.settings import settings


class VertexAIVectorIndex:
    """Manage vector embeddings and search with Vertex AI."""
    
    def __init__(self):
        """Initialize Vertex AI Vector Search."""
        aiplatform.init(
            project=settings.gcp_project_id,
            location=settings.gcp_region
        )
        
        self.embedding_model = TextEmbeddingModel.from_pretrained(settings.embedding_model)
        self.index_id = settings.index_id
        self.endpoint_id = settings.endpoint_id
        self.deployed_index_id = "mm_rag_langchain_deployed_index"  # Deployed index ID
        
        # Initialize index endpoint
        self.index_endpoint = None
        if self.endpoint_id:
            try:
                # Construct full endpoint resource name
                endpoint_name = f"projects/{settings.gcp_project_id}/locations/{settings.gcp_region}/indexEndpoints/{self.endpoint_id}"
                self.index_endpoint = aiplatform.MatchingEngineIndexEndpoint(
                    index_endpoint_name=endpoint_name
                )
            except Exception as e:
                print(f"Warning: Could not initialize index endpoint: {str(e)}")
    
    def generate_embeddings(
        self, 
        texts: List[str],
        task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> List[List[float]]:
        """
        Generate embeddings for texts using Vertex AI text-embedding-005.
        
        Args:
            texts: List of texts to embed
            task_type: Task type for embeddings (RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY)
            
        Returns:
            List of embedding vectors
        """
        try:
            # Create TextEmbeddingInput objects
            inputs = [
                TextEmbeddingInput(text=text, task_type=task_type)
                for text in texts
            ]
            
            # Generate embeddings in batches (API limit is 250 per request)
            batch_size = 250
            all_embeddings = []
            
            for i in range(0, len(inputs), batch_size):
                batch = inputs[i:i + batch_size]
                embeddings = self.embedding_model.get_embeddings(batch)
                all_embeddings.extend([emb.values for emb in embeddings])
            
            return all_embeddings
            
        except Exception as e:
            raise Exception(f"Error generating embeddings: {str(e)}")
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a search query.
        
        Args:
            query: Search query text
            
        Returns:
            Query embedding vector
        """
        try:
            input_obj = TextEmbeddingInput(text=query, task_type="RETRIEVAL_QUERY")
            embedding = self.embedding_model.get_embeddings([input_obj])[0]
            return embedding.values
            
        except Exception as e:
            raise Exception(f"Error generating query embedding: {str(e)}")
    
    def search_similar(
        self,
        query_embedding: List[float],
        num_neighbors: int = None,
        filter_criteria: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors using Vertex AI Vector Search.
        
        Args:
            query_embedding: Query vector
            num_neighbors: Number of nearest neighbors to return
            filter_criteria: Optional filters for search
            
        Returns:
            List of search results with IDs and distances
        """
        if not self.index_endpoint:
            raise Exception("Index endpoint not initialized. Please check your endpoint_id.")
        
        try:
            num_neighbors = num_neighbors or settings.num_neighbors
            
            # Perform vector search using deployed index ID
            response = self.index_endpoint.find_neighbors(
                deployed_index_id=self.deployed_index_id,
                queries=[query_embedding],
                num_neighbors=num_neighbors
            )
            
            # Parse results
            results = []
            for neighbor in response[0]:
                result = {
                    "id": neighbor.id,
                    "distance": float(neighbor.distance),
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            raise Exception(f"Error searching similar vectors: {str(e)}")
    
    def index_embeddings(
        self,
        embeddings: List[List[float]],
        ids: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Index embeddings to Vertex AI Vector Search.
        
        Note: This requires the index to be created and configured beforehand.
        This method creates embedding records that can be uploaded.
        
        Args:
            embeddings: List of embedding vectors
            ids: List of unique IDs for each embedding
            metadata: Optional metadata for each embedding
            
        Returns:
            True if successful
        """
        try:
            # This is a placeholder for actual indexing
            # In production, you would:
            # 1. Store embeddings in a format compatible with Vertex AI (e.g., JSON or Avro)
            # 2. Upload to GCS
            # 3. Update the index using the Vertex AI API
            
            print(f"Prepared {len(embeddings)} embeddings for indexing")
            print("Note: Actual index update requires uploading to GCS and calling index.update()")
            
            return True
            
        except Exception as e:
            raise Exception(f"Error indexing embeddings: {str(e)}")
    
    def batch_embed_documents(
        self,
        documents: List[Dict[str, Any]],
        text_field: str = "content"
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for a batch of documents.
        
        Args:
            documents: List of documents
            text_field: Field containing text to embed
            
        Returns:
            Documents with added 'embedding' field
        """
        try:
            texts = [doc.get(text_field, "") for doc in documents]
            embeddings = self.generate_embeddings(texts)
            
            # Add embeddings to documents
            for doc, embedding in zip(documents, embeddings):
                doc["embedding"] = embedding
            
            return documents
            
        except Exception as e:
            raise Exception(f"Error batch embedding documents: {str(e)}")
    
    def compute_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        return float(similarity)
    
    def rerank_by_similarity(
        self,
        query_embedding: List[float],
        candidates: List[Dict[str, Any]],
        embedding_field: str = "embedding",
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Re-rank candidates by similarity to query.
        
        Args:
            query_embedding: Query embedding vector
            candidates: List of candidate documents with embeddings
            embedding_field: Field name containing embeddings
            top_k: Number of top results to return
            
        Returns:
            Re-ranked list of candidates
        """
        try:
            # Compute similarity scores
            for candidate in candidates:
                if embedding_field in candidate:
                    similarity = self.compute_similarity(
                        query_embedding,
                        candidate[embedding_field]
                    )
                    candidate["similarity_score"] = similarity
                else:
                    candidate["similarity_score"] = 0.0
            
            # Sort by similarity (descending)
            ranked = sorted(
                candidates,
                key=lambda x: x.get("similarity_score", 0.0),
                reverse=True
            )
            
            if top_k:
                ranked = ranked[:top_k]
            
            return ranked
            
        except Exception as e:
            raise Exception(f"Error re-ranking by similarity: {str(e)}")
