"""Multimodal RAG chain for question answering with citations."""

import re
import base64
from typing import List, Dict, Any, Optional, Callable

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_vertexai import ChatVertexAI


class MultimodalRAGChain:
    """
    Multimodal RAG chain for question answering.
    
    Processes queries over mixed text, table, and image content.
    Returns answers with source citations.
    
    Based on notebook chain_multimodal_rag pattern.
    """
    
    def __init__(
        self,
        retriever,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        prompt_template: Optional[str] = None
    ):
        """
        Initialize RAG chain.
        
        Args:
            retriever: Document retriever (MultiSourceRetriever or LangChain retriever)
            model_name: Vertex AI model name
            project_id: GCP project ID
            location: GCP region
            temperature: Model temperature
            max_output_tokens: Maximum tokens in response
            prompt_template: Custom prompt template (uses default if None)
        """
        self.retriever = retriever
        self.model_name = model_name
        
        # Initialize LLM
        self.llm = ChatVertexAI(
            model=model_name,
            project=project_id,
            location=location,
            temperature=temperature,
            max_tokens=max_output_tokens
        )
        
        # Set prompt template
        if prompt_template:
            self.prompt_template = prompt_template
        else:
            self.prompt_template = self._get_default_prompt()
        
        # Build chain
        self.chain = self._build_chain()
    
    def _get_default_prompt(self) -> str:
        """
        Get default prompt template for financial analysis.
        
        Returns:
            Default prompt string
        """
        return """You are a financial analyst tasked with providing investment advice.
You will be given a mix of text, tables, and image(s) usually of charts or graphs.
Use this information to provide investment advice related to the user's question.

IMPORTANT: Always cite your sources by mentioning specific document elements (e.g., "According to Table 1..." or "As shown in the revenue chart...").

User-provided question: {question}

Text and / or tables:
{formatted_texts}"""
    
    def _looks_like_base64(self, sb: str) -> bool:
        """Check if string looks like base64."""
        return re.match("^[A-Za-z0-9+/]+[=]{0,2}$", sb) is not None
    
    def _is_image_data(self, b64data: str) -> bool:
        """Check if base64 data is an image."""
        image_signatures = {
            b"\xff\xd8\xff": "jpg",
            b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a": "png",
            b"\x47\x49\x46\x38": "gif",
            b"\x52\x49\x46\x46": "webp",
        }
        try:
            header = base64.b64decode(b64data)[:8]
            for sig, _ in image_signatures.items():
                if header.startswith(sig):
                    return True
            return False
        except Exception:
            return False
    
    def split_image_text_types(self, docs: List[Any]) -> Dict[str, List[str]]:
        """
        Split documents into images and texts.
        
        Args:
            docs: List of documents (can be Document objects or strings)
            
        Returns:
            Dict with 'images' and 'texts' lists
        """
        b64_images = []
        texts = []
        
        for doc in docs:
            # Extract content from Document objects
            if isinstance(doc, Document):
                content = doc.page_content
            else:
                content = doc
            
            # Classify as image or text
            if self._looks_like_base64(content) and self._is_image_data(content):
                b64_images.append(content)
            else:
                texts.append(content)
        
        return {"images": b64_images, "texts": texts}
    
    def create_multimodal_prompt(self, data_dict: Dict[str, Any]) -> List[HumanMessage]:
        """
        Create multimodal prompt with text and images.
        
        Args:
            data_dict: Dict with 'question' and 'context' (with 'images' and 'texts')
            
        Returns:
            List containing HumanMessage with multimodal content
        """
        # Format text context
        formatted_texts = "\n".join(data_dict["context"]["texts"])
        
        # Create text message
        text_content = self.prompt_template.format(
            question=data_dict["question"],
            formatted_texts=formatted_texts
        )
        
        # Build message list
        messages = [{"type": "text", "text": text_content}]
        
        # Add images if present
        if data_dict["context"]["images"]:
            for image in data_dict["context"]["images"]:
                messages.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image}"}
                })
        
        return [HumanMessage(content=messages)]
    
    def _build_chain(self):
        """
        Build LangChain RAG chain.
        
        Returns:
            Runnable chain
        """
        chain = (
            {
                "context": (
                    self.retriever
                    | RunnableLambda(self.split_image_text_types)
                ),
                "question": RunnablePassthrough(),
            }
            | RunnableLambda(self.create_multimodal_prompt)
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def invoke(self, query: str) -> str:
        """
        Run RAG chain on a query.
        
        Args:
            query: User question
            
        Returns:
            Generated answer string
        """
        return self.chain.invoke(query)
    
    def invoke_with_sources(
        self,
        query: str,
        k: int = 10
    ) -> Dict[str, Any]:
        """
        Run RAG chain and return answer with source documents.
        
        Args:
            query: User question
            k: Number of documents to retrieve
            
        Returns:
            Dict with 'answer' and 'sources' (dict with 'texts' and 'images')
        """
        # Retrieve documents
        if hasattr(self.retriever, 'get_relevant_documents'):
            docs = self.retriever.get_relevant_documents(query, limit=k)
        else:
            # Fallback for standard LangChain retrievers
            docs = self.retriever.invoke(query)
        
        # Split into images and texts
        sources = self.split_image_text_types(docs)
        
        # Generate answer
        answer = self.invoke(query)
        
        return {
            "answer": answer,
            "sources": sources
        }
    
    def batch_invoke(
        self,
        queries: List[str],
        config: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Process multiple queries in batch.
        
        Args:
            queries: List of user questions
            config: Optional batch configuration
            
        Returns:
            List of generated answers
        """
        return self.chain.batch(queries, config=config)
    
    def stream(self, query: str):
        """
        Stream RAG chain response.
        
        Args:
            query: User question
            
        Yields:
            Response chunks
        """
        for chunk in self.chain.stream(query):
            yield chunk
    
    def update_prompt(self, new_prompt: str):
        """
        Update prompt template and rebuild chain.
        
        Args:
            new_prompt: New prompt template string
        """
        self.prompt_template = new_prompt
        self.chain = self._build_chain()
    
    def update_retriever(self, new_retriever):
        """
        Update retriever and rebuild chain.
        
        Args:
            new_retriever: New retriever instance
        """
        self.retriever = new_retriever
        self.chain = self._build_chain()


class CitationRAGChain(MultimodalRAGChain):
    """
    Extended RAG chain with explicit source citation extraction.
    
    Post-processes LLM output to extract and validate citations.
    """
    
    def __init__(
        self,
        retriever,
        model_name: str = "gemini-2.0-flash",
        project_id: str = "cognel",
        location: str = "us-central1",
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        citation_format: str = "inline"
    ):
        """
        Initialize citation RAG chain.
        
        Args:
            retriever: Document retriever
            model_name: Vertex AI model
            project_id: GCP project
            location: GCP region
            temperature: Model temperature
            max_output_tokens: Max output tokens
            citation_format: Citation format ('inline', 'footnote', 'endnote')
        """
        super().__init__(
            retriever=retriever,
            model_name=model_name,
            project_id=project_id,
            location=location,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )
        self.citation_format = citation_format
    
    def _get_default_prompt(self) -> str:
        """
        Get prompt with citation instructions.
        
        Returns:
            Prompt string with citation requirements
        """
        return """You are a financial analyst tasked with providing investment advice.
You will be given a mix of text, tables, and image(s) usually of charts or graphs.
Use this information to provide investment advice related to the user's question.

CRITICAL: You MUST cite your sources for every claim using this format:
- For text/tables: [Source: Text/Table N]
- For images/charts: [Source: Chart/Figure N]

Example:
"Revenue increased by 41% in 2021 [Source: Table 1]. This growth was driven by strong performance in cloud services [Source: Text 2]."

User-provided question: {question}

Text and / or tables:
{formatted_texts}"""
    
    def extract_citations(self, answer: str) -> Dict[str, Any]:
        """
        Extract citations from answer.
        
        Args:
            answer: Generated answer with citations
            
        Returns:
            Dict with 'answer' and 'citations' list
        """
        # Pattern to match citations like [Source: Table 1] or [Source: Chart 2]
        citation_pattern = r'\[Source:\s*([^\]]+)\]'
        
        citations = re.findall(citation_pattern, answer)
        
        # Remove duplicates while preserving order
        unique_citations = []
        seen = set()
        for citation in citations:
            if citation not in seen:
                unique_citations.append(citation)
                seen.add(citation)
        
        return {
            "answer": answer,
            "citations": unique_citations,
            "citation_count": len(unique_citations)
        }
    
    def invoke_with_citations(
        self,
        query: str,
        k: int = 10
    ) -> Dict[str, Any]:
        """
        Run RAG with source documents and extracted citations.
        
        Args:
            query: User question
            k: Number of documents to retrieve
            
        Returns:
            Dict with 'answer', 'citations', 'sources'
        """
        # Get answer and sources
        result = self.invoke_with_sources(query, k)
        
        # Extract citations
        citation_data = self.extract_citations(result["answer"])
        
        return {
            "answer": citation_data["answer"],
            "citations": citation_data["citations"],
            "sources": result["sources"],
            "citation_count": citation_data["citation_count"]
        }
