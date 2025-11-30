"""Multi-source retriever combining vector store and document store."""

import uuid
from typing import List, Dict, Any, Optional
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.documents import Document

from ..indexing.vector_store import VertexAIVectorStore
from ..indexing.document_store import FirestoreDocumentStore


class MultiSourceRetriever:
    """
    Multi-vector retriever for RAG system.
    
    Combines:
    - Vector store (Vertex AI) for similarity search on summaries
    - Document store (Firestore) for raw document retrieval
    
    This implements the pattern from the notebook where summaries
    are embedded for search, but full documents are returned.
    """
    
    def __init__(
        self,
        vectorstore: VertexAIVectorStore,
        docstore: FirestoreDocumentStore,
        id_key: str = "doc_id",
        search_kwargs: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize multi-source retriever.
        
        Args:
            vectorstore: Vertex AI vector store instance
            docstore: Firestore document store instance
            id_key: Metadata key for document IDs
            search_kwargs: Additional search parameters
        """
        self.vectorstore = vectorstore
        self.docstore = docstore
        self.id_key = id_key
        self.search_kwargs = search_kwargs or {"k": 4}
        
        # Create LangChain MultiVectorRetriever
        self.retriever = MultiVectorRetriever(
            vectorstore=vectorstore.get_vectorstore,
            docstore=docstore,
            id_key=id_key,
            search_kwargs=self.search_kwargs
        )
    
    def add_documents(
        self,
        documents: List[Document],
        summaries: List[str],
        doc_ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents with their summaries to the retriever.
        
        Args:
            documents: List of full Document objects (stored in docstore)
            summaries: List of document summaries (embedded in vectorstore)
            doc_ids: Optional list of document IDs (generated if not provided)
            
        Returns:
            List of document IDs
        """
        # Generate IDs if not provided
        if doc_ids is None:
            doc_ids = [str(uuid.uuid4()) for _ in documents]
        
        # Store raw documents in Firestore
        doc_contents = [doc.page_content for doc in documents]
        self.docstore.mset(list(zip(doc_ids, doc_contents)))
        
        # Create summary documents with metadata linking to raw docs
        summary_docs = [
            Document(
                page_content=summary,
                metadata={self.id_key: doc_ids[i], **documents[i].metadata}
            )
            for i, summary in enumerate(summaries)
        ]
        
        # Add summaries to vector store
        self.vectorstore.add_documents(summary_docs)
        
        return doc_ids
    
    def add_text_and_table_documents(
        self,
        texts: List[str],
        tables: List[str],
        text_summaries: List[str],
        table_summaries: List[str],
        base_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, List[str]]:
        """
        Add text and table documents separately.
        
        Args:
            texts: List of text content
            tables: List of table content
            text_summaries: Summaries of texts
            table_summaries: Summaries of tables
            base_metadata: Common metadata for all documents
            
        Returns:
            Dict with 'text_ids' and 'table_ids'
        """
        base_metadata = base_metadata or {}
        
        # Create text documents
        text_docs = [
            Document(
                page_content=text,
                metadata={**base_metadata, "element_type": "text"}
            )
            for text in texts
        ]
        
        # Create table documents
        table_docs = [
            Document(
                page_content=table,
                metadata={**base_metadata, "element_type": "table"}
            )
            for table in tables
        ]
        
        # Add texts
        text_ids = self.add_documents(text_docs, text_summaries)
        
        # Add tables
        table_ids = self.add_documents(table_docs, table_summaries)
        
        return {
            "text_ids": text_ids,
            "table_ids": table_ids
        }
    
    def add_images(
        self,
        image_base64_list: List[str],
        image_summaries: List[str],
        base_metadata: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Add base64-encoded images with summaries.
        
        Args:
            image_base64_list: List of base64 image strings
            image_summaries: Summaries of images
            base_metadata: Common metadata for all images
            
        Returns:
            List of image document IDs
        """
        base_metadata = base_metadata or {}
        
        # Create image documents
        image_docs = [
            Document(
                page_content=img_base64,
                metadata={**base_metadata, "element_type": "image"}
            )
            for img_base64 in image_base64_list
        ]
        
        # Add images
        return self.add_documents(image_docs, image_summaries)
    
    def get_relevant_documents(
        self,
        query: str,
        limit: Optional[int] = None
    ) -> List[str]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            limit: Maximum number of results (overrides search_kwargs)
            
        Returns:
            List of raw document contents
        """
        if limit:
            self.retriever.search_kwargs = {"k": limit}
        
        # Use underlying MultiVectorRetriever
        return self.retriever.get_relevant_documents(query)
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search using similarity on summaries.
        
        Args:
            query: Search query
            k: Number of results
            filter: Metadata filter
            
        Returns:
            List of summary Document objects (not raw content)
        """
        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter
        )
    
    def as_langchain_retriever(self):
        """
        Get underlying LangChain retriever interface.
        
        Returns:
            MultiVectorRetriever object
        """
        return self.retriever
