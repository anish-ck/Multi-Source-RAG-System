"""Gemini-based answer generation with citations."""

from typing import List, Dict, Any, Optional
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig
from config.settings import settings


class GeminiGenerator:
    """Generate answers using Gemini with source citations."""
    
    def __init__(self):
        """Initialize Gemini generator."""
        vertexai.init(
            project=settings.gcp_project_id,
            location=settings.gcp_region
        )
        
        self.model = GenerativeModel(settings.generation_model)
        
        # Default generation config
        self.generation_config = GenerationConfig(
            temperature=0.2,
            top_p=0.8,
            top_k=40,
            max_output_tokens=2048,
        )
    
    def generate_answer(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        include_citations: bool = True
    ) -> Dict[str, Any]:
        """
        Generate answer with citations.
        
        Args:
            query: User query
            context_documents: Retrieved and re-ranked documents
            include_citations: Whether to include source citations
            
        Returns:
            Dictionary with answer and metadata
        """
        if not context_documents:
            return {
                "answer": "I don't have enough information to answer this question.",
                "sources": [],
                "confidence": 0.0
            }
        
        try:
            # Prepare context from documents
            context = self._prepare_context(context_documents)
            
            # Create prompt
            prompt = self._create_prompt(query, context, include_citations)
            
            # Generate response
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            
            answer_text = response.text
            
            # Extract citations if included
            sources = self._extract_sources(context_documents, include_citations)
            
            return {
                "answer": answer_text,
                "sources": sources,
                "confidence": self._estimate_confidence(context_documents),
                "num_sources": len(sources),
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "confidence": 0.0
            }
    
    def _prepare_context(self, documents: List[Dict[str, Any]]) -> str:
        """
        Prepare context string from documents.
        
        Args:
            documents: List of context documents
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            content = doc.get("content", "")
            metadata = doc.get("metadata", {})
            source = metadata.get("source", f"Source {i}")
            
            # Format: [1] Source: content
            context_parts.append(f"[{i}] {source}:\n{content}\n")
        
        return "\n".join(context_parts)
    
    def _create_prompt(
        self,
        query: str,
        context: str,
        include_citations: bool
    ) -> str:
        """
        Create prompt for Gemini.
        
        Args:
            query: User query
            context: Formatted context
            include_citations: Whether to request citations
            
        Returns:
            Formatted prompt
        """
        citation_instruction = ""
        if include_citations:
            citation_instruction = """
When using information from the sources, cite them using the format [number] inline in your answer.
For example: "According to the documentation [1], the API uses OAuth 2.0 for authentication."
"""
        
        prompt = f"""You are a helpful AI assistant that answers questions based on provided context documents.

Context Documents:
{context}

User Question: {query}

Instructions:
- Answer the question using ONLY information from the provided context documents
- Be precise and factual
- If the context doesn't contain enough information to fully answer the question, acknowledge this
{citation_instruction}
- Provide a clear, well-structured answer

Answer:"""
        
        return prompt
    
    def _extract_sources(
        self,
        documents: List[Dict[str, Any]],
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Extract source information from documents.
        
        Args:
            documents: Context documents
            include_metadata: Whether to include full metadata
            
        Returns:
            List of source information
        """
        sources = []
        
        for i, doc in enumerate(documents, 1):
            metadata = doc.get("metadata", {})
            
            source_info = {
                "index": i,
                "source": metadata.get("source", f"Source {i}"),
                "type": metadata.get("source_type", "unknown"),
            }
            
            if include_metadata:
                # Add additional metadata
                if "title" in metadata:
                    source_info["title"] = metadata["title"]
                if "page_number" in metadata:
                    source_info["page"] = metadata["page_number"]
                if "url" in metadata:
                    source_info["url"] = metadata["url"]
            
            sources.append(source_info)
        
        return sources
    
    def _estimate_confidence(self, documents: List[Dict[str, Any]]) -> float:
        """
        Estimate confidence based on retrieval scores.
        
        Args:
            documents: Retrieved documents
            
        Returns:
            Confidence score (0-1)
        """
        if not documents:
            return 0.0
        
        # Use average of retrieval scores
        scores = []
        for doc in documents:
            score = (
                doc.get("rerank_score") or
                doc.get("retrieval_score") or
                doc.get("similarity_score") or
                0.5
            )
            scores.append(score)
        
        return sum(scores) / len(scores) if scores else 0.5
    
    def generate_summary(
        self,
        documents: List[Dict[str, Any]],
        max_length: int = 500
    ) -> str:
        """
        Generate a summary of documents.
        
        Args:
            documents: List of documents to summarize
            max_length: Maximum summary length in words
            
        Returns:
            Summary text
        """
        if not documents:
            return "No documents to summarize."
        
        try:
            # Prepare content
            contents = [doc.get("content", "") for doc in documents]
            combined_content = "\n\n".join(contents[:5])  # Limit to first 5 docs
            
            prompt = f"""Summarize the following documents in approximately {max_length} words:

{combined_content[:4000]}

Summary:"""
            
            response = self.model.generate_content(
                prompt,
                generation_config=GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=max_length * 2
                )
            )
            
            return response.text
            
        except Exception as e:
            return f"Error generating summary: {str(e)}"
    
    def ask_followup(
        self,
        original_query: str,
        original_answer: str,
        followup_query: str,
        context_documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Answer a follow-up question with conversation context.
        
        Args:
            original_query: Original user query
            original_answer: Previous answer
            followup_query: Follow-up question
            context_documents: Context documents
            
        Returns:
            Answer dictionary
        """
        # Prepare context
        context = self._prepare_context(context_documents)
        
        prompt = f"""Previous conversation:
User: {original_query}
Assistant: {original_answer}

Context Documents:
{context}

Follow-up Question: {followup_query}

Answer the follow-up question using the context and previous conversation. Include citations [number] when referencing sources.

Answer:"""
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            
            return {
                "answer": response.text,
                "sources": self._extract_sources(context_documents),
                "is_followup": True
            }
            
        except Exception as e:
            return {
                "answer": f"Error: {str(e)}",
                "sources": [],
                "is_followup": True
            }
