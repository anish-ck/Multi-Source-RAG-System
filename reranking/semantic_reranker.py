"""Semantic re-ranking using Gemini for context fusion."""

from typing import List, Dict, Any
from google.cloud import aiplatform
import vertexai
from vertexai.generative_models import GenerativeModel
from config.settings import settings


class SemanticReranker:
    """Re-rank and fuse retrieved contexts using semantic understanding."""
    
    def __init__(self):
        """Initialize semantic reranker with Gemini."""
        vertexai.init(
            project=settings.gcp_project_id,
            location=settings.gcp_region
        )
        
        self.model = GenerativeModel(settings.generation_model)
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Re-rank documents by semantic relevance to query.
        
        Args:
            query: Search query
            documents: List of retrieved documents
            top_k: Number of top documents to return
            
        Returns:
            Re-ranked list of documents
        """
        if not documents:
            return []
        
        top_k = top_k or settings.top_k_rerank
        
        try:
            # Score each document for relevance
            scored_docs = []
            
            for doc in documents:
                content = doc.get("content", "")
                
                # Use Gemini to score relevance
                relevance_score = self._score_relevance(query, content)
                
                doc["rerank_score"] = relevance_score
                scored_docs.append(doc)
            
            # Sort by rerank score (descending)
            ranked_docs = sorted(
                scored_docs,
                key=lambda x: x.get("rerank_score", 0.0),
                reverse=True
            )
            
            return ranked_docs[:top_k]
            
        except Exception as e:
            print(f"Error in re-ranking: {str(e)}")
            # Fallback to original order
            return documents[:top_k]
    
    def _score_relevance(self, query: str, content: str) -> float:
        """
        Score relevance of content to query using Gemini.
        
        Args:
            query: Search query
            content: Document content
            
        Returns:
            Relevance score (0-1)
        """
        try:
            # Create prompt for relevance scoring
            prompt = f"""Rate the relevance of the following content to the query on a scale of 0 to 1, where 0 is completely irrelevant and 1 is perfectly relevant.

Query: {query}

Content: {content[:1000]}

Provide only a number between 0 and 1 as your response."""
            
            response = self.model.generate_content(prompt)
            
            # Parse score from response
            score_text = response.text.strip()
            
            # Try to extract numerical score
            import re
            match = re.search(r'0?\.\d+|1\.0|1|0', score_text)
            if match:
                score = float(match.group())
                return min(max(score, 0.0), 1.0)  # Clamp to [0, 1]
            
            return 0.5  # Default score if parsing fails
            
        except Exception as e:
            print(f"Error scoring relevance: {str(e)}")
            return 0.5
    
    def fuse_contexts(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        max_length: int = 2000
    ) -> str:
        """
        Fuse multiple document contexts into a coherent summary.
        
        Args:
            query: Original query
            documents: List of retrieved documents
            max_length: Maximum length of fused context
            
        Returns:
            Fused context string
        """
        if not documents:
            return ""
        
        try:
            # Combine document contents
            combined_contents = []
            for i, doc in enumerate(documents, 1):
                content = doc.get("content", "")
                source = doc.get("metadata", {}).get("source", f"Document {i}")
                combined_contents.append(f"[Source {i}: {source}]\n{content}\n")
            
            all_content = "\n".join(combined_contents)
            
            # If content is short enough, return as-is
            if len(all_content) <= max_length:
                return all_content
            
            # Otherwise, ask Gemini to create a coherent fusion
            fusion_prompt = f"""Given the following query and multiple source documents, create a coherent summary that combines the most relevant information while preserving source attributions.

Query: {query}

Documents:
{all_content[:4000]}

Create a comprehensive but concise summary (max {max_length} characters) that answers the query using information from the sources. Maintain source references."""
            
            response = self.model.generate_content(fusion_prompt)
            return response.text[:max_length]
            
        except Exception as e:
            print(f"Error fusing contexts: {str(e)}")
            # Fallback: concatenate and truncate
            return all_content[:max_length]
    
    def merge_retrieval_results(
        self,
        results_list: List[List[Dict[str, Any]]],
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Merge and re-rank results from multiple retrievers.
        
        Args:
            results_list: List of result lists from different retrievers
            query: Original query
            top_k: Number of final results
            
        Returns:
            Merged and re-ranked results
        """
        # Combine all results
        all_results = []
        seen_contents = set()
        
        for results in results_list:
            for result in results:
                content = result.get("content", "")
                
                # Deduplicate by content
                if content and content not in seen_contents:
                    all_results.append(result)
                    seen_contents.add(content)
        
        # Re-rank the merged results
        return self.rerank(query, all_results, top_k)
    
    def reciprocal_rank_fusion(
        self,
        results_list: List[List[Dict[str, Any]]],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Merge results using Reciprocal Rank Fusion (RRF).
        
        Args:
            results_list: List of result lists from different retrievers
            k: Constant for RRF formula (default: 60)
            
        Returns:
            Fused and ranked results
        """
        # Calculate RRF scores
        rrf_scores = {}
        
        for results in results_list:
            for rank, result in enumerate(results, 1):
                # Use content as key for deduplication
                content = result.get("content", "")
                if not content:
                    continue
                
                if content not in rrf_scores:
                    rrf_scores[content] = {
                        "score": 0.0,
                        "doc": result
                    }
                
                # RRF formula: 1 / (k + rank)
                rrf_scores[content]["score"] += 1 / (k + rank)
        
        # Sort by RRF score
        sorted_results = sorted(
            rrf_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )
        
        # Extract documents and add RRF score
        final_results = []
        for item in sorted_results:
            doc = item["doc"]
            doc["rrf_score"] = item["score"]
            final_results.append(doc)
        
        return final_results
