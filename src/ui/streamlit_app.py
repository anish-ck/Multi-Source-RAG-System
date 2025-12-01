"""Streamlit UI for Multi-Source RAG system - Premium SaaS Quality."""

import os
import sys
import base64
from pathlib import Path
from typing import Optional, List, Dict, Any

import streamlit as st
from PIL import Image
import pandas as pd
from langchain_core.documents import Document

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


# Page configuration with dark theme
st.set_page_config(
    page_title="Multi-Source RAG | Enterprise AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Premium Multi-Source RAG System powered by Vertex AI"
    }
)

# Premium Custom CSS - Airbnb/Notion/Linear inspired
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 100%);
        color: #e0e0e0;
    }
    
    /* Headers with gradient */
    .gradient-header {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }
    
    .sub-gradient-header {
        background: linear-gradient(90deg, #a855f7, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Poppins', sans-serif;
        font-weight: 600;
        font-size: 1.5rem;
    }
    
    .subtitle {
        color: #9ca3af;
        font-size: 1.1rem;
        font-weight: 400;
        margin-bottom: 2rem;
    }
    
    /* Modern Cards */
    .modern-card {
        background: rgba(30, 30, 30, 0.8);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 1.5rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .modern-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(106, 17, 203, 0.2);
    }
    
    /* Chat bubbles */
    .user-message {
        background: linear-gradient(135deg, #7c3aed, #6366f1);
        border-radius: 18px;
        padding: 16px 20px;
        margin: 12px 0;
        color: white;
        box-shadow: 0 2px 8px rgba(124, 58, 237, 0.3);
        max-width: 85%;
        margin-left: auto;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #1e3a8a, #1e40af);
        border-radius: 18px;
        padding: 16px 20px;
        margin: 12px 0;
        color: white;
        box-shadow: 0 2px 8px rgba(30, 58, 138, 0.3);
        max-width: 85%;
    }
    
    /* Chips */
    .chip {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 4px;
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: white;
    }
    
    .chip-factual {
        background: linear-gradient(135deg, #059669, #10b981);
        border: none;
    }
    
    .chip-exploratory {
        background: linear-gradient(135deg, #7c3aed, #a855f7);
        border: none;
    }
    
    .chip-comparative {
        background: linear-gradient(135deg, #ea580c, #f97316);
        border: none;
    }
    
    .chip-text {
        background: linear-gradient(135deg, #0891b2, #06b6d4);
        border: none;
    }
    
    .chip-table {
        background: linear-gradient(135deg, #7c2d12, #ea580c);
        border: none;
    }
    
    .chip-image {
        background: linear-gradient(135deg, #be185d, #ec4899);
        border: none;
    }
    
    /* Image Grid */
    .image-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
        gap: 16px;
        margin: 16px 0;
    }
    
    .image-card {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        background: rgba(30, 30, 30, 0.6);
    }
    
    .image-card:hover {
        transform: scale(1.03);
        box-shadow: 0 8px 20px rgba(106, 17, 203, 0.4);
    }
    
    .image-card img {
        width: 100%;
        height: auto;
        display: block;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a2e 100%);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(106, 17, 203, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(106, 17, 203, 0.5);
    }
    
    /* Empty State */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: #9ca3af;
    }
    
    .empty-state-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
        opacity: 0.6;
    }
    
    .empty-state-text {
        font-size: 1.2rem;
        font-weight: 500;
        color: #6b7280;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem 0;
        color: #6b7280;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        margin-top: 3rem;
    }
    
    /* Progress indicators */
    .stProgress > div > div {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
    }
    
    /* Input fields */
    .stTextInput>div>div>input,
    .stTextArea>div>div>textarea {
        background: rgba(30, 30, 30, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 12px;
        color: white;
    }
    
    /* Dividers */
    hr {
        border-color: rgba(255, 255, 255, 0.1);
        margin: 2rem 0;
    }
    
    /* Tooltips */
    .tooltip {
        position: relative;
        display: inline-block;
    }
    
    .tooltip:hover::after {
        content: attr(data-tooltip);
        position: absolute;
        background: rgba(0, 0, 0, 0.9);
        color: white;
        padding: 8px 12px;
        border-radius: 8px;
        font-size: 0.85rem;
        white-space: nowrap;
        z-index: 1000;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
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
        if "last_uploaded_source" not in st.session_state:
            st.session_state.last_uploaded_source = None
    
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
        """Render premium application header."""
        st.markdown("""
        <div style="text-align: center; padding: 2rem 0;">
            <div class="gradient-header">⚡ Multi-Source RAG</div>
            <div class="subtitle">Enterprise AI Knowledge Engine powered by Vertex AI</div>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Render premium sidebar with collapsible sections."""
        with st.sidebar:
            st.markdown('<div class="sub-gradient-header">▶ Data Sources</div>', unsafe_allow_html=True)
            st.markdown("---")
            
            # File upload section with expander
            with st.expander("▣ Upload Documents", expanded=True):
                uploaded_files = st.file_uploader(
                    "Drag & drop or browse files",
                    type=["pdf", "csv", "txt"],
                    accept_multiple_files=True,
                    help="Supported formats: PDF, CSV, TXT",
                    label_visibility="collapsed"
                )
                if uploaded_files:
                    st.success(f"✓ {len(uploaded_files)} file(s) selected")
            
            # URL input with expander
            with st.expander("◉ Web URLs", expanded=False):
                url_input = st.text_area(
                    "Enter URLs (one per line)",
                    height=120,
                    placeholder="https://example.com/page1\nhttps://example.com/page2",
                    help="Scrape content from web pages",
                    label_visibility="visible"
                )
                if url_input:
                    url_count = len([u for u in url_input.split("\n") if u.strip()])
                    st.info(f"→ {url_count} URL(s) entered")
            
            # BigQuery input with expander
            with st.expander("▦ BigQuery", expanded=False):
                bq_query = st.text_area(
                    "SQL Query",
                    height=120,
                    placeholder="SELECT * FROM `project.dataset.table` LIMIT 100",
                    help="Query data from BigQuery tables",
                    label_visibility="visible"
                )
                if bq_query:
                    st.info("✓ Query ready")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Process button with gradient
            process_col1, process_col2 = st.columns([3, 1])
            with process_col1:
                if st.button("▶ Process Data", type="primary", use_container_width=True):
                    # Clear previous messages when processing new data
                    st.session_state.messages = []
                    self.process_data_sources(uploaded_files, url_input, bq_query)
            
            st.markdown("---")
            
            # Settings section
            st.markdown('<div class="sub-gradient-header">⚙ Settings</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            self.top_k = st.slider(
                "▤ Retrieval Results",
                min_value=2,
                max_value=10,
                value=4,
                help="Number of documents to retrieve per query"
            )
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                self.use_reranking = st.checkbox(
                    "◉ Re-ranking",
                    value=True,
                    help="Enable hybrid re-ranking"
                )
            with col2:
                self.show_sources = st.checkbox(
                    "▣ Sources",
                    value=True,
                    help="Show source documents"
                )
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Clear chat button
            if st.button("◈ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
            
            st.markdown("---")
            
            # System info card
            st.markdown('<div class="sub-gradient-header">ⓘ System Info</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="modern-card" style="font-size: 0.85rem;">
                <div style="margin-bottom: 8px;">
                    <strong>▣ Project:</strong><br/>
                    <code>{self.project_id}</code>
                </div>
                <div style="margin-bottom: 8px;">
                    <strong>◉ Region:</strong><br/>
                    <code>{self.region}</code>
                </div>
                <div>
                    <strong>▦ Bucket:</strong><br/>
                    <code>{self.bucket}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    def process_data_sources(
        self,
        uploaded_files: Optional[List] = None,
        url_input: Optional[str] = None,
        bq_query: Optional[str] = None
    ):
        """Process uploaded data sources with premium UI feedback."""
        self._init_components()
        
        status_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        try:
            total_docs = 0
            total_steps = 0
            
            # Count total steps
            if uploaded_files:
                total_steps += len(uploaded_files)
            if url_input:
                urls = [url.strip() for url in url_input.split("\n") if url.strip()]
                total_steps += len(urls)
            if bq_query:
                total_steps += 1
            
            if total_steps == 0:
                st.warning("⚠️ Please provide at least one data source")
                return
            
            current_step = 0
            
            # Process uploaded files
            if uploaded_files:
                for i, uploaded_file in enumerate(uploaded_files):
                    status_placeholder.info(f"⟳ Processing file {i+1}/{len(uploaded_files)}: {uploaded_file.name}...")
                    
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
                        docs = [Document(
                            page_content=content,
                            metadata={"source": uploaded_file.name, "element_type": "text"}
                        )]
                    
                    # Process and index
                    self._process_and_index_documents(docs, uploaded_file.name)
                    
                    total_docs += len(docs)
                    current_step += 1
                    progress_bar.progress(current_step / total_steps)
                    
                    # Clean up
                    os.remove(temp_path)
            
            # Process URLs
            if url_input:
                urls = [url.strip() for url in url_input.split("\n") if url.strip()]
                if urls:
                    for idx, url in enumerate(urls):
                        status_placeholder.info(f"◉ Scraping URL {idx+1}/{len(urls)}: {url}...")
                        
                        # Fix: load_web expects a list of URLs
                        docs = self.loader.load_web([url])
                        self._process_and_index_documents(docs, url)
                        total_docs += len(docs)
                        
                        current_step += 1
                        progress_bar.progress(current_step / total_steps)
            
            # Process BigQuery
            if bq_query:
                status_placeholder.info("▦ Querying BigQuery...")
                
                # Fix: BigQuery loader call with query parameter
                docs = self.loader.load_bigquery(query=bq_query)
                self._process_and_index_documents(docs, "BigQuery")
                total_docs += len(docs)
                
                current_step += 1
                progress_bar.progress(1.0)
            
            # Success with premium styling
            progress_bar.empty()
            status_placeholder.success(f"✅ Successfully processed **{total_docs} document(s)** from **{total_steps} source(s)**!")
            st.session_state.documents_uploaded = True
            st.balloons()
            
        except Exception as e:
            progress_bar.empty()
            status_placeholder.error(f"✗ Error processing data: {str(e)}")
            with st.expander("◈ Error Details"):
                import traceback
                st.code(traceback.format_exc())
    
    def _process_and_index_documents(self, docs: List, source_name: str):
        """Process and index documents with premium UI feedback."""
        try:
            with st.spinner(f"⟳ Processing elements from {source_name}..."):
                
                # Separate text and images
                texts = []
                images = []
                tables = []
                
                for doc in docs:
                    # Handle both Document objects and dictionaries
                    if isinstance(doc, Document):
                        # LangChain Document object
                        element_type = doc.metadata.get("element_type", "text")
                        content = doc.page_content
                    elif hasattr(doc, 'metadata'):
                        # Document-like object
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
                
                # Display element breakdown with chips
                st.markdown(f"""
                <div style="margin: 12px 0;">
                    <span class="chip chip-text">▣ {len(texts)} Texts</span>
                    <span class="chip chip-table">▦ {len(tables)} Tables</span>
                    <span class="chip chip-image">▨ {len(images)} Images</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Summarize texts and tables together
                text_summaries = []
                table_summaries = []
                if texts or tables:
                    with st.spinner("◆ Summarizing texts and tables..."):
                        text_summaries, table_summaries = self.text_summarizer.summarize(
                            texts=texts,
                            tables=tables,
                            summarize_texts=False,  # Don't summarize plain text, only tables
                            max_concurrency=5
                        )
                
                # Summarize images (add summarize method if needed)
                image_summaries = []
                if images:
                    with st.spinner("◈ Analyzing images..."):
                        # Check if summarize method exists, otherwise use summarize_image
                        if hasattr(self.image_summarizer, 'summarize'):
                            image_summaries = self.image_summarizer.summarize(images)
                        else:
                            # Fallback: call summarize_image for each
                            image_summaries = [
                                self.image_summarizer.summarize_image(img) 
                                for img in images
                            ]
                
                # Create Document objects (ensure all are proper LangChain Documents)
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
                
                # Index documents
                if all_docs:
                    with st.spinner(f"▶ Indexing {len(all_docs)} documents..."):
                        self.retriever.add_documents(all_docs, all_summaries)
                    st.success(f"✅ Indexed **{len(all_docs)} documents** from {source_name}")
                else:
                    st.warning(f"⚠️ No documents to index from {source_name}")
                    
        except Exception as e:
            st.error(f"✗ Error processing {source_name}: {str(e)}")
            with st.expander("◈ Error Details"):
                import traceback
                st.code(traceback.format_exc())
    
    def render_chat_interface(self):
        """Render premium chat interface."""
        st.markdown('<div class="sub-gradient-header">▶ Ask Questions</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Empty state when no documents
        if not st.session_state.documents_uploaded and len(st.session_state.messages) == 0:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-state-icon">▣</div>
                <div class="empty-state-text">No documents uploaded yet</div>
                <p style="color: #9ca3af; margin-top: 12px;">
                    Upload documents, add URLs, or connect to BigQuery to get started
                </p>
            </div>
            """, unsafe_allow_html=True)
            return
        
        # Display chat messages with premium styling
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="user-message">
                    <strong>◉ You</strong><br/>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="assistant-message">
                    <strong>⚡ Assistant</strong><br/>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
                
                # Show query metadata with chips
                if "query_type" in message or "strategy" in message:
                    chips_html = "<div style='margin: 8px 0;'>"
                    
                    if "query_type" in message:
                        qt = message["query_type"]
                        chip_class = f"chip chip-{qt.lower()}" if qt.lower() in ['factual', 'exploratory', 'comparative'] else "chip"
                        chips_html += f"<span class='{chip_class}'>◉ {qt}</span>"
                    
                    if "strategy" in message:
                        chips_html += f"<span class='chip'>◈ {message['strategy']}</span>"
                    
                    chips_html += "</div>"
                    st.markdown(chips_html, unsafe_allow_html=True)
                
                # Show sources if available
                if "sources" in message and self.show_sources:
                    with st.expander("▣ View Sources & Citations"):
                        self._render_sources(message["sources"])
                        
                        # Show citations
                        if "citations" in message and message["citations"]:
                            st.markdown("**▸ Citations:**")
                            for citation in message["citations"]:
                                st.markdown(f"- {citation}")
        
        # Chat input
        if prompt := st.chat_input("▶ Ask anything about your documents...", key="chat_input"):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message immediately
            st.markdown(f"""
            <div class="user-message">
                <strong>◉ You</strong><br/>
                {prompt}
            </div>
            """, unsafe_allow_html=True)
            
            # Generate response
            self._generate_response(prompt)
            
            # Rerun to update display
            st.rerun()
    
    def _generate_response(self, query: str):
        """Generate RAG response with premium UI feedback."""
        self._init_components()
        
        response_placeholder = st.empty()
        
        with st.spinner("◈ Analyzing your question..."):
            try:
                # Route query
                routing = self.router.route(query)
                query_type = routing['query_type'].value
                strategy = routing['strategy'].value
                
                # Show routing info with color-coded chips
                chip_class = f"chip-{query_type.lower()}" if query_type.lower() in ['factual', 'exploratory', 'comparative'] else ""
                
                st.markdown(f"""
                <div style="margin: 12px 0;">
                    <span class="chip {chip_class}">◉ {query_type}</span>
                    <span class="chip">◈ {strategy}</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Get answer with citations
                with st.spinner("◆ Generating answer..."):
                    result = self.rag_chain.invoke_with_citations(query, k=self.top_k)
                
                # Display answer in assistant bubble
                st.markdown(f"""
                <div class="assistant-message">
                    <strong>⚡ Assistant</strong><br/>
                    {result["answer"]}
                </div>
                """, unsafe_allow_html=True)
                
                # Store message with metadata
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "citations": result["citations"],
                    "query_type": query_type,
                    "strategy": strategy
                })
                
                # Show citations
                if result["citations"]:
                    st.markdown("**▸ Citations:**")
                    for citation in result["citations"]:
                        st.markdown(f"- {citation}")
                
            except Exception as e:
                st.error(f"✗ Error generating response: {str(e)}")
                with st.expander("◈ Error Details"):
                    import traceback
                    st.code(traceback.format_exc())
    
    def _render_sources(self, sources: Dict[str, List[str]]):
        """Render source documents with premium styling."""
        # Text sources with modern cards
        if sources.get("texts"):
            st.markdown('<div class="sub-gradient-header" style="font-size: 1.1rem;">▣ Text Sources</div>', 
                       unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            for i, text in enumerate(sources["texts"][:5], 1):
                with st.expander(f"▸ Text Source {i}", expanded=(i == 1)):
                    st.markdown(f"""
                    <div class="modern-card">
                        {text[:800] + "..." if len(text) > 800 else text}
                    </div>
                    """, unsafe_allow_html=True)
        
        # Table sources
        if sources.get("tables"):
            st.markdown('<div class="sub-gradient-header" style="font-size: 1.1rem;">▦ Table Sources</div>', 
                       unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            for i, table in enumerate(sources["tables"][:3], 1):
                with st.expander(f"▸ Table {i}", expanded=False):
                    st.markdown(f"""
                    <div class="modern-card">
                        <pre style="white-space: pre-wrap; font-size: 0.85rem;">{table[:600] + "..." if len(table) > 600 else table}</pre>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Image sources with premium grid
        if sources.get("images"):
            st.markdown('<div class="sub-gradient-header" style="font-size: 1.1rem;">▨ Image Sources</div>', 
                       unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Create image grid
            cols = st.columns(3)
            for i, img_b64 in enumerate(sources["images"][:6]):
                with cols[i % 3]:
                    try:
                        img_data = base64.b64decode(img_b64)
                        st.markdown(f"""
                        <div class="image-card">
                            <img src="data:image/png;base64,{img_b64}" alt="Source Image {i+1}" />
                        </div>
                        <p style="text-align: center; color: #9ca3af; font-size: 0.85rem; margin-top: 8px;">
                            Image {i+1}
                        </p>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.warning(f"⚠ Failed to display image {i+1}")
    
    def run(self):
        """Run premium Streamlit app."""
        self.render_header()
        self.render_sidebar()
        self.render_chat_interface()
        
        # Premium footer
        st.markdown("""
        <div class="footer">
            <div style="margin-bottom: 8px;">
                <strong>Multi-Source RAG System</strong> v1.0.0
            </div>
            <div>
                Powered by <strong>Vertex AI</strong> • <strong>LangChain</strong> • <strong>Firestore</strong>
            </div>
            <div style="margin-top: 8px; font-size: 0.75rem;">
                Built for Enterprise AI Applications
            </div>
        </div>
        """, unsafe_allow_html=True)


def run_app():
    """Main entry point for Streamlit app."""
    app = RAGApp()
    app.run()


if __name__ == "__main__":
    run_app()
