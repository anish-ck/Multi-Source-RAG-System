"""Streamlit UI for Multi-Source RAG system."""

import os
import sys
import base64
from pathlib import Path
from typing import Optional, List, Dict, Any

import streamlit as st
from PIL import Image
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.ingestion.unified_loader import UnifiedDocumentLoader
from src.processing.summarization import TextSummarizer, ImageSummarizer
from src.processing.chunking import DocumentChunker
from src.indexing.document_store import FirestoreDocumentStore
from src.indexing.vector_store import VertexAIVectorStore
from src.retrieval.multi_retriever import MultiSourceRetriever
from src.retrieval.reranker import HybridReranker
from src.retrieval.query_router import QueryRouter, QueryType, RetrieverStrategy
from src.generation.rag_chain import CitationRAGChain


# Page configuration
st.set_page_config(
    page_title="Multi-Source RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1f77b4;
    font-weight: bold;
    margin-bottom: 1rem;
}
.sub-header {
    font-size: 1.2rem;
    color: #666;
    margin-bottom: 2rem;
}
.source-box {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    margin-top: 1rem;
}
.citation {
    color: #1f77b4;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


class RAGApp:
    """Streamlit RAG application."""
    
    def __init__(self):
        """Initialize RAG components."""
        # Configuration from environment or defaults
        self.project_id = os.getenv("GCP_PROJECT_ID", "cognel")
        self.region = os.getenv("GCP_REGION", "us-central1")
        self.bucket = os.getenv("GCS_BUCKET", "cognel-rag-bucket")
        self.index_id = os.getenv("VERTEX_INDEX_ID", "7047370355765149696")
        self.endpoint_id = os.getenv("VERTEX_ENDPOINT_ID", "4440956051889586176")
        
        # Initialize session state
        self._init_session_state()
        
        # Initialize components (lazy loading)
        self._components_initialized = False
    
    def _init_session_state(self):
        """Initialize Streamlit session state."""
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "documents_uploaded" not in st.session_state:
            st.session_state.documents_uploaded = False
        if "processing_status" not in st.session_state:
            st.session_state.processing_status = None
    
    def _init_components(self):
        """Initialize RAG components (lazy loading)."""
        if self._components_initialized:
            return
        
        with st.spinner("Initializing RAG system..."):
            # Ingestion
            self.loader = UnifiedDocumentLoader(
                project_id=self.project_id,
                bucket_name=self.bucket
            )
            
            # Processing
            self.text_summarizer = TextSummarizer(
                project_id=self.project_id,
                location=self.region
            )
            self.image_summarizer = ImageSummarizer(
                project_id=self.project_id,
                location=self.region
            )
            self.chunker = DocumentChunker()
            
            # Indexing
            self.docstore = FirestoreDocumentStore(
                project_id=self.project_id,
                database_name="multisource-rag",
                collection_name="rag_documents"
            )
            self.vectorstore = VertexAIVectorStore(
                project_id=self.project_id,
                region=self.region,
                gcs_bucket_name=self.bucket,
                index_id=self.index_id,
                endpoint_id=self.endpoint_id
            )
            
            # Retrieval
            self.retriever = MultiSourceRetriever(
                vectorstore=self.vectorstore,
                docstore=self.docstore
            )
            self.reranker = HybridReranker(
                project_id=self.project_id,
                location=self.region
            )
            self.router = QueryRouter(
                project_id=self.project_id,
                location=self.region
            )
            
            # Generation
            self.rag_chain = CitationRAGChain(
                retriever=self.retriever.as_langchain_retriever(),
                project_id=self.project_id,
                location=self.region
            )
        
        self._components_initialized = True
    
    def render_header(self):
        """Render application header."""
        st.markdown('<div class="main-header">🔍 Advanced Multi-Source RAG</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-header">Enterprise Knowledge Base with Vertex AI</div>',
            unsafe_allow_html=True
        )
    
    def render_sidebar(self):
        """Render sidebar with controls."""
        with st.sidebar:
            st.header("📁 Data Sources")
            
            # File upload section
            st.subheader("Upload Documents")
            uploaded_files = st.file_uploader(
                "Choose files",
                type=["pdf", "csv", "txt"],
                accept_multiple_files=True,
                help="Upload PDF, CSV, or text files"
            )
            
            # URL input
            st.subheader("Web URLs")
            url_input = st.text_area(
                "Enter URLs (one per line)",
                height=100,
                help="Enter web page URLs to scrape"
            )
            
            # BigQuery input
            st.subheader("BigQuery")
            bq_query = st.text_area(
                "SQL Query",
                height=100,
                help="Enter BigQuery SQL query"
            )
            
            # Process button
            if st.button("🚀 Process Data", type="primary"):
                self.process_data_sources(uploaded_files, url_input, bq_query)
            
            st.divider()
            
            # Settings
            st.header("⚙️ Settings")
            
            self.top_k = st.slider(
                "Number of results",
                min_value=2,
                max_value=10,
                value=4,
                help="Number of documents to retrieve"
            )
            
            self.use_reranking = st.checkbox(
                "Enable re-ranking",
                value=True,
                help="Use hybrid re-ranking for better results"
            )
            
            self.show_sources = st.checkbox(
                "Show sources",
                value=True,
                help="Display source documents and citations"
            )
            
            st.divider()
            
            # System info
            st.header("ℹ️ System Info")
            st.info(f"""
            **Project:** {self.project_id}
            **Region:** {self.region}
            **Bucket:** {self.bucket}
            """)
    
    def process_data_sources(
        self,
        uploaded_files: Optional[List] = None,
        url_input: Optional[str] = None,
        bq_query: Optional[str] = None
    ):
        """Process uploaded data sources."""
        self._init_components()
        
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        try:
            total_docs = 0
            
            # Process uploaded files
            if uploaded_files:
                status_placeholder.info(f"Processing {len(uploaded_files)} file(s)...")
                
                for i, uploaded_file in enumerate(uploaded_files):
                    # Save temporary file
                    temp_path = f"/tmp/{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Load based on file type
                    if uploaded_file.name.endswith(".pdf"):
                        docs = self.loader.load_pdf(temp_path)
                    elif uploaded_file.name.endswith(".csv"):
                        docs = self.loader.load_csv(temp_path)
                    else:
                        with open(temp_path, "r") as f:
                            content = f.read()
                        docs = [{"page_content": content, "metadata": {"source": uploaded_file.name}}]
                    
                    # Process and index
                    self._process_and_index_documents(docs, uploaded_file.name)
                    
                    total_docs += len(docs)
                    progress_bar.progress((i + 1) / len(uploaded_files))
                    
                    # Clean up
                    os.remove(temp_path)
            
            # Process URLs
            if url_input:
                urls = [url.strip() for url in url_input.split("\n") if url.strip()]
                if urls:
                    status_placeholder.info(f"Scraping {len(urls)} URL(s)...")
                    
                    for url in urls:
                        docs = self.loader.load_web(url)
                        self._process_and_index_documents(docs, url)
                        total_docs += len(docs)
            
            # Process BigQuery
            if bq_query:
                status_placeholder.info("Querying BigQuery...")
                docs = self.loader.load_bigquery(bq_query)
                self._process_and_index_documents(docs, "BigQuery")
                total_docs += len(docs)
            
            # Success
            progress_bar.progress(1.0)
            st.session_state.documents_uploaded = True
            st.success(f"✅ Successfully processed {total_docs} document(s)!")
            
        except Exception as e:
            st.error(f"❌ Error processing data: {str(e)}")
    
    def _process_and_index_documents(self, docs: List[Dict], source_name: str):
        """Process and index documents."""
        try:
            st.write(f"📄 Processing {len(docs)} elements from {source_name}...")
            
            # Separate text and images
            texts = []
            images = []
            tables = []
            
            for doc in docs:
                # Handle both Document objects and dictionaries
                if hasattr(doc, 'metadata'):
                    # LangChain Document object
                    element_type = doc.metadata.get("element_type", "text")
                    content = doc.page_content
                else:
                    # Dictionary
                    element_type = doc.get("metadata", {}).get("element_type", "text")
                    content = doc.get("page_content", "")
                
                if element_type == "image":
                    images.append(content)
                elif element_type == "table":
                    tables.append(content)
                else:
                    texts.append(content)
            
            st.write(f"Found: {len(texts)} texts, {len(tables)} tables, {len(images)} images")
            
            # Summarize texts and tables together
            text_summaries = []
            table_summaries = []
            if texts or tables:
                st.write("Summarizing texts and tables...")
                text_summaries, table_summaries = self.text_summarizer.summarize(
                    texts=texts,
                    tables=tables,
                    summarize_texts=False,  # Don't summarize plain text, only tables
                    max_concurrency=5
                )
            
            # Summarize images
            image_summaries = []
            if images:
                st.write("Summarizing images...")
                image_summaries = self.image_summarizer.summarize(images)
            
            # Create document objects
            from langchain_core.documents import Document
            
            all_docs = []
            all_summaries = []
            
            for i, text in enumerate(texts):
                all_docs.append(Document(
                    page_content=text,
                    metadata={"source": source_name, "element_type": "text"}
                ))
                all_summaries.append(text_summaries[i] if i < len(text_summaries) else text[:200])
            
            for i, table in enumerate(tables):
                all_docs.append(Document(
                    page_content=table,
                    metadata={"source": source_name, "element_type": "table"}
                ))
                all_summaries.append(table_summaries[i] if i < len(table_summaries) else table[:200])
            
            for i, image in enumerate(images):
                all_docs.append(Document(
                    page_content=image,
                    metadata={"source": source_name, "element_type": "image"}
                ))
                all_summaries.append(image_summaries[i] if i < len(image_summaries) else "Image")
            
            # Index
            if all_docs:
                st.write(f"Indexing {len(all_docs)} documents...")
                self.retriever.add_documents(all_docs, all_summaries)
                st.success(f"✅ Indexed {len(all_docs)} documents from {source_name}")
            else:
                st.warning(f"⚠️ No documents to index from {source_name}")
                
        except Exception as e:
            st.error(f"❌ Error processing {source_name}: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
    
    def render_chat_interface(self):
        """Render chat interface."""
        st.header("💬 Ask Questions")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if "sources" in message and self.show_sources:
                    with st.expander("📚 Sources"):
                        self._render_sources(message["sources"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                self._generate_response(prompt)
    
    def _generate_response(self, query: str):
        """Generate RAG response."""
        self._init_components()
        
        with st.spinner("Thinking..."):
            try:
                # Route query
                routing = self.router.route(query)
                
                # Show routing info
                st.info(f"Query Type: {routing['query_type'].value} | Strategy: {routing['strategy'].value}")
                
                # Get answer with citations
                result = self.rag_chain.invoke_with_citations(query, k=self.top_k)
                
                # Display answer
                st.markdown(result["answer"])
                
                # Store message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "citations": result["citations"]
                })
                
                # Show citations
                if result["citations"]:
                    st.markdown("**Citations:**")
                    for citation in result["citations"]:
                        st.markdown(f"- {citation}")
                
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")
    
    def _render_sources(self, sources: Dict[str, List[str]]):
        """Render source documents."""
        # Text sources
        if sources["texts"]:
            st.subheader("Text Sources")
            for i, text in enumerate(sources["texts"][:3], 1):
                with st.expander(f"Text {i}"):
                    st.text(text[:500] + "..." if len(text) > 500 else text)
        
        # Image sources
        if sources["images"]:
            st.subheader("Image Sources")
            cols = st.columns(3)
            for i, img_b64 in enumerate(sources["images"][:3]):
                with cols[i % 3]:
                    try:
                        img_data = base64.b64decode(img_b64)
                        st.image(img_data, caption=f"Image {i+1}")
                    except:
                        st.warning(f"Failed to display image {i+1}")
    
    def run(self):
        """Run Streamlit app."""
        self.render_header()
        self.render_sidebar()
        self.render_chat_interface()


def run_app():
    """Main entry point for Streamlit app."""
    app = RAGApp()
    app.run()


if __name__ == "__main__":
    run_app()
