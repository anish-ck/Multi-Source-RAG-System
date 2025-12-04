"""Streamlit web application for Multi-Source RAG system."""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import settings
from ingestion import PDFLoader, WebLoader, CSVLoader
from processing import TextChunker, TextCleaner, MetadataExtractor
from storage import FirestoreManager, GCSManager
from indexing import VertexAIVectorIndex, GraphIndex
from retrieval import VectorRetriever, SentenceWindowRetriever, GraphRetriever
from reranking import SemanticReranker
from generation import GeminiGenerator

# Page config
st.set_page_config(
    page_title="Multi-Source RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = 0
if "graph_index" not in st.session_state:
    st.session_state.graph_index = GraphIndex()
if "indexed_chunks" not in st.session_state:
    st.session_state.indexed_chunks = []  # Store chunks with embeddings locally


@st.cache_resource
def initialize_components():
    """Initialize RAG system components."""
    return {
        "pdf_loader": PDFLoader(),
        "web_loader": WebLoader(),
        "csv_loader": CSVLoader(),
        "chunker": TextChunker(),
        "cleaner": TextCleaner(),
        "metadata_extractor": MetadataExtractor(),
        "firestore": FirestoreManager(),
        "gcs": GCSManager(),
        "vector_index": VertexAIVectorIndex(),
        "vector_retriever": VectorRetriever(),
        "sentence_retriever": SentenceWindowRetriever(),
        "reranker": SemanticReranker(),
        "generator": GeminiGenerator(),
    }


def process_documents(components, uploaded_files, urls, csv_files):
    """Process uploaded documents through the RAG pipeline."""
    all_documents = []
    
    with st.spinner("Loading documents..."):
        # Process PDFs
        for uploaded_file in uploaded_files:
            if uploaded_file.type == "application/pdf":
                pdf_bytes = uploaded_file.read()
                docs = components["pdf_loader"].load_from_bytes(pdf_bytes, uploaded_file.name)
                all_documents.extend(docs)
        
        # Process URLs
        if urls:
            url_list = [u.strip() for u in urls.split("\n") if u.strip()]
            for url in url_list:
                try:
                    docs = components["web_loader"].load_from_url(url)
                    all_documents.extend(docs)
                except Exception as e:
                    st.warning(f"Failed to load {url}: {str(e)}")
        
        # Process CSV files
        for csv_file in csv_files:
            csv_bytes = csv_file.read()
            docs = components["csv_loader"].load_from_bytes(csv_bytes, csv_file.name)
            all_documents.extend(docs)
    
    if not all_documents:
        st.error("No documents were loaded.")
        return 0
    
    with st.spinner("Processing documents..."):
        # Clean documents
        all_documents = components["cleaner"].clean_documents(all_documents)
        
        # Extract metadata
        all_documents = components["metadata_extractor"].extract_metadata(all_documents)
        
        # Chunk documents
        chunked_docs = components["chunker"].chunk_documents(all_documents)
        
        st.info(f"Created {len(chunked_docs)} chunks from {len(all_documents)} documents")
    
    with st.spinner("Storing in Firestore..."):
        # Store in Firestore
        for i, doc in enumerate(all_documents):
            doc["doc_id"] = f"doc_{st.session_state.documents_processed + i}"
        
        components["firestore"].store_documents(all_documents)
        
        # Store chunks
        for i, chunk in enumerate(chunked_docs):
            chunk["chunk_id"] = f"chunk_{st.session_state.documents_processed}_{i}"
            chunk["parent_doc_id"] = chunk.get("metadata", {}).get("source", "")
        
        components["firestore"].store_chunks(chunked_docs)
    
    with st.spinner("Generating embeddings..."):
        # Generate embeddings
        chunked_docs = components["vector_index"].batch_embed_documents(chunked_docs)
        
        # Store chunks with embeddings in session for local search
        st.session_state.indexed_chunks.extend(chunked_docs)
    
    with st.spinner("Building knowledge graph..."):
        # Build graph index
        st.session_state.graph_index.build_graph_from_documents(all_documents)
    
    st.session_state.documents_processed += len(all_documents)
    
    return len(all_documents)


def query_rag_system(components, query, use_multi_retriever=True):
    """Query the RAG system and generate answer."""
    
    with st.spinner("Retrieving relevant documents..."):
        # Multi-retriever approach
        all_results = []
        
        # Local vector search from session state
        if st.session_state.indexed_chunks:
            import numpy as np
            
            # Generate query embedding
            query_embedding = components["vector_index"].generate_query_embedding(query)
            
            # Search locally stored chunks
            scored_chunks = []
            for chunk in st.session_state.indexed_chunks:
                if "embedding" in chunk:
                    # Calculate cosine similarity
                    chunk_emb = np.array(chunk["embedding"])
                    query_emb = np.array(query_embedding)
                    similarity = np.dot(chunk_emb, query_emb) / (np.linalg.norm(chunk_emb) * np.linalg.norm(query_emb))
                    
                    chunk_copy = chunk.copy()
                    chunk_copy["retrieval_score"] = float(similarity)
                    chunk_copy["retrieval_method"] = "local_vector_search"
                    scored_chunks.append(chunk_copy)
            
            # Sort by similarity and get top 10
            scored_chunks.sort(key=lambda x: x["retrieval_score"], reverse=True)
            vector_results = scored_chunks[:10]
            all_results.append(vector_results)
        else:
            st.warning("No documents indexed yet. Please upload documents first.")
        
        if use_multi_retriever and st.session_state.graph_index.graph.number_of_nodes() > 0:
            # Graph-based retrieval
            graph_retriever = GraphRetriever(st.session_state.graph_index)
            graph_results = graph_retriever.retrieve(query, top_k=5)
            all_results.append(graph_results)
        
        st.info(f"Retrieved {sum(len(r) for r in all_results)} documents from {len(all_results)} retrievers")
    
    with st.spinner("Re-ranking results..."):
        # Merge and re-rank
        merged_results = components["reranker"].reciprocal_rank_fusion(all_results)
        top_results = merged_results[:5]
    
    with st.spinner("Generating answer..."):
        # Generate answer
        result = components["generator"].generate_answer(
            query=query,
            context_documents=top_results,
            include_citations=True
        )
    
    return result, top_results


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🔍 Multi-Source RAG for Enterprise Knowledge Base")
    st.markdown("Advanced Q&A system powered by Google Cloud AI")
    
    # Initialize components
    components = initialize_components()
    
    # Sidebar for document ingestion
    with st.sidebar:
        st.header("📥 Document Ingestion")
        
        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )
        
        st.subheader("Web URLs")
        urls = st.text_area(
            "Enter URLs (one per line)",
            placeholder="https://example.com\nhttps://example.com/page2"
        )
        
        st.subheader("Upload CSV/Excel")
        csv_files = st.file_uploader(
            "Choose CSV files",
            type=["csv", "xlsx"],
            accept_multiple_files=True
        )
        
        if st.button("📤 Process Documents", type="primary"):
            num_docs = process_documents(components, uploaded_files, urls, csv_files)
            if num_docs > 0:
                st.success(f"✅ Processed {num_docs} documents!")
        
        st.divider()
        
        st.metric("Documents Processed", st.session_state.documents_processed)
        
        # Graph statistics
        if st.session_state.graph_index.graph.number_of_nodes() > 0:
            stats = st.session_state.graph_index.get_graph_statistics()
            st.metric("Knowledge Graph Entities", stats["num_nodes"])
            st.metric("Relationships", stats["num_edges"])
    
    # Main chat interface
    st.header("💬 Ask Questions")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources"):
                    for source in message["sources"]:
                        st.markdown(f"**[{source['index']}]** {source['source']} ({source['type']})")
    
    # Query input
    if prompt := st.chat_input("Enter your question..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            use_multi = st.session_state.documents_processed > 0
            result, contexts = query_rag_system(components, prompt, use_multi_retriever=use_multi)
            
            # Display answer
            st.markdown(result["answer"])
            
            # Display confidence
            confidence = result.get("confidence", 0.0)
            st.progress(confidence, text=f"Confidence: {confidence:.0%}")
            
            # Display sources
            if result["sources"]:
                with st.expander("📚 View Sources", expanded=True):
                    for source in result["sources"]:
                        st.markdown(f"**[{source['index']}]** {source['source']} ({source['type']})")
            
            # Save assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            })
    
    # Advanced options
    with st.expander("⚙️ Advanced Options"):
        st.write("**System Configuration**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.text(f"GCP Project: {settings.gcp_project_id}")
            st.text(f"Region: {settings.gcp_region}")
            st.text(f"Embedding Model: {settings.embedding_model}")
        
        with col2:
            st.text(f"Generation Model: {settings.generation_model}")
            st.text(f"Firestore DB: {settings.firestore_database}")
            st.text(f"GCS Bucket: {settings.gcs_bucket}")
        
        if st.button("🔄 Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
