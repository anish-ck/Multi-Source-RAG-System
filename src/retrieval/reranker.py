"""Re-ranking and fusion algorithms for multi-source retrieval."""

from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import logging

from langchain_core.documents import Document
from langchain_google_vertexai import ChatVertexAI


logger = logging.getLogger(__name__)


class ReciprocalRankFusion:
    """
    Reciprocal Rank Fusion (RRF) for combining multiple retriever results.
    
    RRF algorithm:
    score(doc) = sum over all rankers: 1 / (k + rank(doc))
    
    This is simpler than weighted scoring and works well in practice.
    """
    
    def __init__(self, k: int = 60):
        """
        Initialize RRF.
        
        Args:
            k: Constant to prevent division issues (default 60 from paper)
        """
        self.k = k
    
    def fuse(
        self,
        ranked_lists: List[List[Document]],
        top_k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        """
        Fuse multiple ranked document lists using RRF.
        
        Args:
            ranked_lists: List of ranked document lists (each from a retriever)
            top_k: Return top K results (all if None)
            
        Returns:
            List of (Document, score) tuples sorted by RRF score
        """
        # Track RRF scores by document content (using page_content as key)
        doc_scores = defaultdict(float)
        doc_objects = {}  # Store first occurrence of each doc
        
        # Calculate RRF scores
        for ranked_list in ranked_lists:
            for rank, doc in enumerate(ranked_list):
                # Use page_content as unique key
                doc_key = doc.page_content
                
                # RRF formula: 1 / (k + rank)
                rrf_score = 1.0 / (self.k + rank + 1)
                doc_scores[doc_key] += rrf_score
                
                # Store first occurrence
                if doc_key not in doc_objects:
                    doc_objects[doc_key] = doc
        
        # Sort by RRF score
        sorted_docs = sorted(
            [(doc_objects[key], score) for key, score in doc_scores.items()],
            key=lambda x: x[1],
            reverse=True
        )
        
        if top_k:
            return sorted_docs[:top_k]
        
        return sorted_docs
    
    def fuse_to_documents(
        self,
        ranked_lists: List[List[Document]],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Fuse and return only documents (without scores).
        
        Args:
            ranked_lists: List of ranked document lists
            top_k: Return top K results
            
        Returns:
            List of Documents sorted by RRF score
        """
        fused = self.fuse(ranked_lists, top_k)
        return [doc for doc, _ in fused]


class GeminiReranker:
    """
    Gemini-based semantic re-ranking for retrieved documents.
    
    Uses Gemini to assess relevance of each document to the query
    and re-orders results based on semantic understanding.
    """
    
    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        temperature: float = 0.0
    ):
        """
        Initialize Gemini reranker.
        
        Args:
            model_name: Vertex AI model name
            project_id: GCP project ID
            location: GCP region
            temperature: Model temperature (0 for deterministic)
        """
        self.llm = ChatVertexAI(
            model=model_name,
            project=project_id,
            location=location,
            temperature=temperature,
            max_tokens=100  # Short responses for scoring
        )
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        """
        Re-rank documents using Gemini semantic scoring.
        
        Args:
            query: User query
            documents: List of documents to re-rank
            top_k: Return top K results (all if None)
            
        Returns:
            List of (Document, relevance_score) tuples
        """
        scored_docs = []
        
        for doc in documents:
            # Create relevance scoring prompt
            prompt = self._create_scoring_prompt(query, doc)
            
            try:
                # Get relevance score from Gemini
                response = self.llm.invoke(prompt)
                score = self._parse_score(response.content)
                scored_docs.append((doc, score))
            except Exception as e:
                logger.warning(f"Failed to score document: {e}")
                # Default low score on failure
                scored_docs.append((doc, 0.0))
        
        # Sort by score
        sorted_docs = sorted(
            scored_docs,
            key=lambda x: x[1],
            reverse=True
        )
        
        if top_k:
            return sorted_docs[:top_k]
        
        return sorted_docs
    
    def rerank_to_documents(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Re-rank and return only documents (without scores).
        
        Args:
            query: User query
            documents: List of documents to re-rank
            top_k: Return top K results
            
        Returns:
            List of Documents sorted by relevance
        """
        reranked = self.rerank(query, documents, top_k)
        return [doc for doc, _ in reranked]
    
    def _create_scoring_prompt(self, query: str, document: Document) -> str:
        """
        Create prompt for relevance scoring.
        
        Args:
            query: User query
            document: Document to score
            
        Returns:
            Scoring prompt string
        """
        # Extract first 500 chars to avoid token limits
        doc_preview = document.page_content[:500]
        
        return f"""Rate the relevance of the following document to the query on a scale of 0-10.
Respond with ONLY a number between 0 and 10.

Query: {query}

Document:
{doc_preview}

Relevance score (0-10):"""
    
    def _parse_score(self, response: str) -> float:
        """
        Parse Gemini response to extract score.
        
        Args:
            response: LLM response string
            
        Returns:
            Normalized score (0.0-1.0)
        """
        try:
            # Extract number from response
            score_str = response.strip().split()[0]
            score = float(score_str)
            
            # Normalize to 0-1 range
            return max(0.0, min(score / 10.0, 1.0))
        except (ValueError, IndexError):
            logger.warning(f"Failed to parse score: {response}")
            return 0.0


class HybridReranker:
    """
    Hybrid re-ranker combining RRF and Gemini semantic scoring.
    
    Uses RRF for fast initial fusion, then Gemini for semantic refinement.
    """
    
    def __init__(
        self,
        rrf_k: int = 60,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        rrf_weight: float = 0.3,
        gemini_weight: float = 0.7
    ):
        """
        Initialize hybrid reranker.
        
        Args:
            rrf_k: RRF constant
            model_name: Vertex AI model
            project_id: GCP project
            location: GCP region
            rrf_weight: Weight for RRF scores (0-1)
            gemini_weight: Weight for Gemini scores (0-1)
        """
        self.rrf = ReciprocalRankFusion(k=rrf_k)
        self.gemini = GeminiReranker(
            model_name=model_name,
            project_id=project_id,
            location=location
        )
        self.rrf_weight = rrf_weight
        self.gemini_weight = gemini_weight
    
    def rerank(
        self,
        query: str,
        ranked_lists: List[List[Document]],
        top_k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        """
        Hybrid re-ranking: RRF fusion + Gemini semantic scoring.
        
        Args:
            query: User query
            ranked_lists: Multiple ranked document lists
            top_k: Return top K results
            
        Returns:
            List of (Document, combined_score) tuples
        """
        # Step 1: RRF fusion
        rrf_results = self.rrf.fuse(ranked_lists)
        
        # Step 2: Gemini re-ranking on fused results
        docs_only = [doc for doc, _ in rrf_results]
        gemini_results = self.gemini.rerank(query, docs_only)
        
        # Step 3: Combine scores
        # Create lookup for RRF scores
        rrf_scores = {doc.page_content: score for doc, score in rrf_results}
        
        # Normalize and combine
        combined = []
        for doc, gemini_score in gemini_results:
            rrf_score = rrf_scores.get(doc.page_content, 0.0)
            
            # Weighted combination
            combined_score = (
                self.rrf_weight * rrf_score +
                self.gemini_weight * gemini_score
            )
            combined.append((doc, combined_score))
        
        # Sort by combined score
        combined_sorted = sorted(
            combined,
            key=lambda x: x[1],
            reverse=True
        )
        
        if top_k:
            return combined_sorted[:top_k]
        
        return combined_sorted
    
    def rerank_to_documents(
        self,
        query: str,
        ranked_lists: List[List[Document]],
        top_k: Optional[int] = None
    ) -> List[Document]:
        """
        Hybrid re-ranking returning only documents.
        
        Args:
            query: User query
            ranked_lists: Multiple ranked document lists
            top_k: Return top K results
            
        Returns:
            List of Documents sorted by combined score
        """
        reranked = self.rerank(query, ranked_lists, top_k)
        return [doc for doc, _ in reranked]
